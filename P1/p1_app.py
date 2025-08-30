"""
Shiny App for Time Series Analysis Project
This creates an interactive web interface for the time series analysis

To run this app:
1. Install required packages: pip install shiny numpy pandas matplotlib statsmodels
2. Save this file as 'app.py'
3. Run: shiny run app.py
"""

from shiny import App, ui, render, reactive
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf, adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from code import durbin_levinson_algorithm,compute_sample_acvf
import io
import base64

# Define the UI using the simpler API
app_ui = ui.page_fluid(
    ui.h2("Time Series Analysis - Interactive Dashboard"),
    
    ui.navset_tab(
        ui.nav_panel("Part 1: ARIMA Modeling",
            ui.layout_sidebar(
                ui.sidebar(
                    ui.input_file("file1", "Upload CSV file", accept=[".csv"]),
                    ui.input_numeric("p_order", "AR order (p):", value=1, min=0, max=5),
                    ui.input_numeric("d_order", "Differencing (d):", value=1, min=0, max=2),
                    ui.input_numeric("q_order", "MA order (q):", value=1, min=0, max=5),
                    ui.input_numeric("forecast_periods", "Forecast periods:", value=20, min=1, max=100),
                    ui.input_action_button("fit_model", "Fit ARIMA Model"),
                ),
                ui.output_text("model_summary"),
                ui.output_plot("time_series_plot"),
                ui.output_plot("acf_pacf_plot"),
                ui.output_plot("forecast_plot"),
                ui.output_table("forecast_table")
            )
        ),
        
        ui.nav_panel("Part 2: Durbin-Levinson",
            ui.layout_sidebar(
                ui.sidebar(
                    ui.input_radio_buttons(
                        "data_source",
                        "Data Source:",
                        {"simulated": "Simulated AR(2)", "uploaded": "Use uploaded data"}
                    ),
                    ui.input_numeric("ar1_param", "AR(2) φ₁ parameter:", value=1.0, step=0.1),
                    ui.input_numeric("ar2_param", "AR(2) φ₂ parameter:", value=-0.9, step=0.1),
                    ui.input_numeric("sample_size", "Sample size:", value=200, min=50, max=1000),
                    ui.input_numeric("max_lag_dl", "Max lag:", value=20, min=5, max=50),
                    ui.input_action_button("run_dl", "Run Durbin-Levinson"),
                ),
                ui.output_text("dl_summary"),
                ui.output_plot("pacf_comparison_plot"),
                ui.output_table("pacf_table"),
                ui.output_text("ar_order_selection")
            )
        ),
        
        ui.nav_panel("Instructions",
            ui.div(
                ui.h3("How to use this application:"),
                ui.h4("Part 1: ARIMA Modeling"),
                ui.p("1. Upload your time series data in CSV format"),
                ui.p("2. The app will automatically check for stationarity"),
                ui.p("3. Adjust ARIMA parameters (p, d, q) based on ACF/PACF plots"),
                ui.p("4. Click 'Fit ARIMA Model' to fit the model and generate forecasts"),
                ui.p("5. View diagnostics and forecast results"),
                
                ui.h4("Part 2: Durbin-Levinson Algorithm"),
                ui.p("1. Choose between simulated AR(2) data or uploaded data"),
                ui.p("2. For simulated data, set the AR parameters"),
                ui.p("3. Click 'Run Durbin-Levinson' to compute PACF"),
                ui.p("4. Compare results with built-in statsmodels PACF"),
                ui.p("5. View the suggested AR order based on significance tests"),
                
                ui.h4("Data Requirements:"),
                ui.p("• CSV file with date and value columns"),
                ui.p("• For stock data: use 'Adj Close' column"),
                ui.p("• Minimum 50 observations recommended")
            )
        )
    )
)

# Define the server logic
def server(input, output, session):
    # Reactive value to store uploaded data
    data = reactive.Value(None)
    model = reactive.Value(None)
    dl_results = reactive.Value(None)
    
    @reactive.effect
    @reactive.event(input.file1)
    def load_data():
        if input.file1() is not None:
            file_info = input.file1()[0]
            df = pd.read_csv(file_info["datapath"])
            
            # Try to identify date and value columns
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'])
                df.set_index('Date', inplace=True)
            
            # Use Adj Close if available, otherwise use Close or the last numeric column
            if 'Adj Close' in df.columns:
                ts = df['Adj Close']
            elif 'Close' in df.columns:
                ts = df['Close']
            else:
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    ts = df[numeric_cols[-1]]
                else:
                    ts = pd.Series()
            
            data.set(ts)
    
    @output
    @render.text
    def model_summary():
        if data.get() is None or len(data.get()) == 0:
            return "Please upload a CSV file to begin analysis."
        
        ts = data.get()
        try:
            adf_result = adfuller(ts.dropna(), autolag='AIC')
            
            summary = f"Data Summary:\n"
            summary += f"Number of observations: {len(ts)}\n"
            summary += f"Mean: {ts.mean():.2f}\n"
            summary += f"Std Dev: {ts.std():.2f}\n\n"
            summary += f"Stationarity Test (ADF):\n"
            summary += f"ADF Statistic: {adf_result[0]:.6f}\n"
            summary += f"p-value: {adf_result[1]:.6f}\n"
            
            if adf_result[1] <= 0.05:
                summary += "Result: Series is STATIONARY"
            else:
                summary += "Result: Series is NON-STATIONARY (consider differencing)"
            
            return summary
        except Exception as e:
            return f"Error in analysis: {str(e)}"
    
    @output
    @render.plot
    def time_series_plot():
        if data.get() is None or len(data.get()) == 0:
            return None
        
        ts = data.get()
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(range(len(ts)), ts.values)
        ax.set_title("Time Series Plot")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3)
        return fig
    
    @output
    @render.plot
    def acf_pacf_plot():
        if data.get() is None or len(data.get()) == 0:
            return None
        
        ts = data.get()
        
        # Difference if needed
        if input.d_order() > 0:
            for _ in range(input.d_order()):
                ts = ts.diff().dropna()
        
        if len(ts) < 10:
            return None
            
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        plot_acf(ts, lags=min(40, len(ts)//4), ax=axes[0])
        plot_pacf(ts, lags=min(40, len(ts)//4), ax=axes[1], method='ywm')
        axes[0].set_title("ACF")
        axes[1].set_title("PACF")
        plt.tight_layout()
        return fig
    
    @reactive.effect
    @reactive.event(input.fit_model)
    def fit_arima():
        if data.get() is None or len(data.get()) == 0:
            return
        
        ts = data.get()
        p = input.p_order()
        d = input.d_order()
        q = input.q_order()
        
        try:
            arima_model = ARIMA(ts, order=(p, d, q))
            fitted = arima_model.fit()
            model.set(fitted)
        except Exception as e:
            print(f"Error fitting model: {e}")
    
    @output
    @render.plot
    def forecast_plot():
        if model.get() is None:
            return None
        
        try:
            fitted_model = model.get()
            ts = data.get()
            n_periods = input.forecast_periods()
            
            forecast = fitted_model.forecast(steps=n_periods)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            
            # Plot last 100 observations
            recent_data = ts.iloc[-min(100, len(ts)):]
            ax.plot(range(len(recent_data)), recent_data.values, 'b-', label='Historical')
            
            # Plot forecast
            forecast_x = range(len(recent_data), len(recent_data) + n_periods)
            ax.plot(forecast_x, forecast, 'r--', label='Forecast')
            
            ax.set_title(f"ARIMA({input.p_order()},{input.d_order()},{input.q_order()}) Forecast")
            ax.set_xlabel("Time")
            ax.set_ylabel("Value")
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            return fig
        except Exception as e:
            return None
    
    @output
    @render.table
    def forecast_table():
        if model.get() is None:
            return None
        
        try:
            fitted_model = model.get()
            n_periods = min(10, input.forecast_periods())
            
            forecast = fitted_model.forecast(steps=n_periods)
            
            df_forecast = pd.DataFrame({
                'Period': range(1, n_periods + 1),
                'Forecast': forecast.round(2)
            })
            
            return df_forecast
        except Exception as e:
            return None
    
    # Durbin-Levinson outputs
    @output
    @render.text
    def dl_summary():
        if dl_results.get() is None:
            return "Click 'Run Durbin-Levinson' to compute PACF using the algorithm"
        return dl_results.get()['summary']
    
    @reactive.effect
    @reactive.event(input.run_dl)
    def run_durbin_levinson():
        # Generate data based on selection
        if input.data_source() == "simulated":
            np.random.seed(42)
            n = input.sample_size()
            phi1 = input.ar1_param()
            phi2 = input.ar2_param()
            
            x = np.zeros(n)
            x[0] = np.random.randn()
            x[1] = phi1 * x[0] + np.random.randn()
            
            for t in range(2, n):
                x[t] = phi1 * x[t-1] + phi2 * x[t-2] + np.random.randn()
            
            summary = f"Simulated AR(2) with φ₁={phi1}, φ₂={phi2}, n={n}"
        else:
            if data.get() is None or len(data.get()) == 0:
                return
            x = data.get().dropna().values
            summary = f"Using uploaded data with {len(x)} observations"
        
        dl_results.set({
            'data': x,
            'summary': summary
        })
    
    @output
    @render.plot
    def pacf_comparison_plot():
        if dl_results.get() is None:
            return None
        
        x = dl_results.get()['data']
        max_lag = input.max_lag_dl()
        
        # Compute using Durbin-Levinson
        gamma_hat = compute_sample_acvf(x, max_lag)
        phi_matrix, pacf_dl, v_values = durbin_levinson_algorithm(gamma_hat, max_lag)
        
        # Compute using statsmodels
        pacf_sm, _ = pacf(x, nlags=max_lag, method='ywm', alpha=0.05)
        
        # Plot comparison
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        lags = range(1, max_lag + 1)
        
        axes[0].stem(lags, pacf_dl[1:], linefmt='b-', markerfmt='bo')
        axes[0].axhline(y=1.96/np.sqrt(len(x)), color='r', linestyle='--', alpha=0.5)
        axes[0].axhline(y=-1.96/np.sqrt(len(x)), color='r', linestyle='--', alpha=0.5)
        axes[0].set_title('PACF - Durbin-Levinson')
        axes[0].set_xlabel('Lag')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].stem(lags, pacf_sm[1:], linefmt='g-', markerfmt='go')
        axes[1].axhline(y=1.96/np.sqrt(len(x)), color='r', linestyle='--', alpha=0.5)
        axes[1].axhline(y=-1.96/np.sqrt(len(x)), color='r', linestyle='--', alpha=0.5)
        axes[1].set_title('PACF - Statsmodels')
        axes[1].set_xlabel('Lag')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    @output
    @render.table
    def pacf_table():
        if dl_results.get() is None:
            return None
        
        x = dl_results.get()['data']
        max_lag = min(10, input.max_lag_dl())
        
        # Compute both methods
        gamma_hat = compute_sample_acvf(x, max_lag)
        phi_matrix, pacf_dl, _ = durbin_levinson_algorithm(gamma_hat, max_lag)
        pacf_sm, _ = pacf(x, nlags=max_lag, method='ywm', alpha=0.05)
        
        # Create comparison table
        df_comparison = pd.DataFrame({
            'Lag': range(1, max_lag + 1),
            'Durbin-Levinson': pacf_dl[1:max_lag+1].round(4),
            'Statsmodels': pacf_sm[1:max_lag+1].round(4),
            'Difference': (pacf_dl[1:max_lag+1] - pacf_sm[1:max_lag+1]).round(6)
        })
        
        return df_comparison
    
    @output
    @render.text
    def ar_order_selection():
        if dl_results.get() is None:
            return ""
        
        x = dl_results.get()['data']
        max_lag = input.max_lag_dl()
        gamma_hat = compute_sample_acvf(x, max_lag)
        phi_matrix, pacf_values, _ = durbin_levinson_algorithm(gamma_hat, max_lag)
        
        threshold = 1.96 / np.sqrt(len(x))
        
        # Find significant lags
        selected_order = 0
        for p in range(1, len(pacf_values)):
            if abs(pacf_values[p]) >= threshold:
                selected_order = p
        
        result = f"AR Order Selection:\n"
        result += f"Significance threshold: {threshold:.4f}\n"
        result += f"Suggested AR order: {selected_order}\n"
        
        if input.data_source() == "simulated":
            result += f"\nTrue parameters: φ₁={input.ar1_param()}, φ₂={input.ar2_param()}"
            if selected_order >= 2:
                result += f"\nEstimated: φ₁={phi_matrix[2,1]:.4f}, φ₂={phi_matrix[2,2]:.4f}"
        
        return result

# Create the app
app = App(app_ui, server)