# ============================================================================
# SHINY APP FOR INTERACTIVE ANALYSIS
# ============================================================================
# Save this as app.py and run with: shiny run app.py
# Note: This is separate from the main analysis code

from shiny import App, render, ui, reactive
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
import statsmodels.api as sm

# Set style
plt.style.use('default')
sns.set_palette("husl")

# Generate the same data as in main analysis
np.random.seed(42)

# Function to load ANOVA data from StudentsPerformance
def generate_anova_data():
        # Load the StudentsPerformance dataset
        df = pd.read_csv('StudentsPerformance.csv')
        
        # Clean column names
        df.columns = df.columns.str.replace(' ', '_').str.replace('/', '_')
        
        # Group parental education into 3 levels for ANOVA
        education_groups = {
            'some high school': 'Low',
            'high school': 'Low',
            'some college': 'Medium',
            "associate's degree": 'Medium',
            "bachelor's degree": 'High',
            "master's degree": 'High'
        }
        
        df_anova = pd.DataFrame()
        df_anova['ParentalEducation'] = df['parental_level_of_education'].map(education_groups)
        df_anova['TestPrep'] = df['test_preparation_course']
        df_anova['MathScore'] = df['math_score']
        
        # Remove any NaN values
        df_anova = df_anova.dropna()
        
        return df_anova

# Function to load or generate regression data
def load_regression_data():
        # Try to load the actual StudentsPerformance dataset
        df = pd.read_csv('StudentsPerformance.csv')
        
        # Clean column names
        df.columns = df.columns.str.replace(' ', '_').str.replace('/', '_')
        
        # Create numeric features from categorical variables
        df['gender_numeric'] = df['gender'].map({'female': 0, 'male': 1})
        df['lunch_numeric'] = df['lunch'].map({'free/reduced': 0, 'standard': 1})
        df['test_prep_numeric'] = df['test_preparation_course'].map({'none': 0, 'completed': 1})
        
        # Create ordinal encoding for parental education level
        education_mapping = {
            'some high school': 1,
            'high school': 2,
            'some college': 3,
            "associate's degree": 4,
            "bachelor's degree": 5,
            "master's degree": 6
        }
        df['parent_education_numeric'] = df['parental_level_of_education'].map(education_mapping)
        
        return df

# Create UI
app_ui = ui.page_fluid(
    ui.h2("Statistical Analysis Project - Interactive Dashboard"),
    ui.br(),
    
    ui.navset_tab(
        ui.nav_panel("Two-Way ANOVA",
            ui.row(
                ui.column(4,
                    ui.card(
                        ui.card_header("ANOVA Controls"),
                        ui.input_select("education_filter", 
                                      "Select Parental Education Level:",
                                      choices=["All", "Low", "Medium", "High"],
                                      selected="All"),
                        ui.input_select("testprep_filter",
                                      "Select Test Preparation:",
                                      choices=["All", "none", "completed"],
                                      selected="All"),
                        ui.input_checkbox("show_means", 
                                        "Show Group Means", 
                                        value=True),
                        ui.input_checkbox("show_interaction",
                                        "Show Interaction Plot",
                                        value=True),
                        ui.br(),
                        ui.input_action_button("run_anova", 
                                             "Run ANOVA Analysis",
                                             class_="btn btn-primary"),
                    )
                ),
                ui.column(8,
                    ui.output_plot("anova_plot"),
                    ui.br(),
                    ui.output_text_verbatim("anova_results")
                )
            )
        ),
        
        ui.nav_panel("Linear Regression",
            ui.row(
                ui.column(4,
                    ui.card(
                        ui.card_header("Regression Controls"),
                        ui.input_checkbox_group("predictors",
                                               "Select Predictors for Math Score:",
                                               choices=["reading_score", "writing_score", 
                                                      "gender_numeric", "lunch_numeric",
                                                      "test_prep_numeric", "parent_education_numeric"],
                                               selected=["reading_score", "writing_score"]),
                        ui.input_select("plot_type",
                                      "Select Diagnostic Plot:",
                                      choices=["Residuals vs Fitted",
                                             "Q-Q Plot",
                                             "Scale-Location",
                                             "Residuals Histogram"],
                                      selected="Residuals vs Fitted"),
                        ui.br(),
                        ui.input_action_button("run_regression",
                                             "Run Regression Analysis",
                                             class_="btn btn-primary"),
                    )
                ),
                ui.column(8,
                    ui.output_plot("regression_plot"),
                    ui.br(),
                    ui.output_text_verbatim("regression_results")
                )
            )
        ),
        
        ui.nav_panel("Data Explorer",
            ui.row(
                ui.column(4,
                    ui.card(
                        ui.card_header("Data Selection"),
                        ui.input_radio_buttons("dataset_choice",
                                              "Choose Dataset:",
                                              choices=["ANOVA Data", "Regression Data"],
                                              selected="ANOVA Data"),
                        ui.input_numeric("n_rows",
                                       "Number of rows to display:",
                                       value=10,
                                       min=5,
                                       max=50),
                        ui.input_checkbox("show_summary",
                                        "Show Summary Statistics",
                                        value=True)
                    )
                ),
                ui.column(8,
                    ui.output_table("data_table"),
                    ui.br(),
                    ui.output_text_verbatim("data_summary")
                )
            )
        ),
        
        ui.nav_panel("Bartlett Test",
            ui.row(
                ui.column(12,
                    ui.h4("Manual Bartlett Test Implementation"),
                    ui.br(),
                    ui.output_text_verbatim("bartlett_test_output"),
                    ui.br(),
                    ui.output_plot("variance_comparison_plot")
                )
            )
        )
    )
)

# Server logic
def server(input, output, session):
    # Load data once
    df_anova = reactive.Value(generate_anova_data())
    df_regression = reactive.Value(load_regression_data())
    
    # ANOVA Analysis
    @output
    @render.plot
    @reactive.event(input.run_anova)
    def anova_plot():
        df = df_anova.get()
        
        # Apply filters
        if input.education_filter() != "All":
            df = df[df['ParentalEducation'] == input.education_filter()]
        if input.testprep_filter() != "All":
            df = df[df['TestPrep'] == input.testprep_filter()]
        
        fig, axes = plt.subplots(1, 2 if input.show_interaction() else 1, 
                                 figsize=(12 if input.show_interaction() else 6, 5))
        
        if not input.show_interaction():
            axes = [axes]
        
        # Box plot
        df['Group'] = df['ParentalEducation'] + '-' + df['TestPrep']
        sns.boxplot(data=df, x='Group', y='MathScore', ax=axes[0])
        axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45)
        axes[0].set_title('Math Score by Treatment Group')
        
        if input.show_means():
            means = df.groupby('Group')['MathScore'].mean()
            for i, (group, mean) in enumerate(means.items()):
                axes[0].text(i, mean, f'{mean:.1f}', ha='center', va='bottom')
        
        # Interaction plot
        if input.show_interaction():
            interaction_data = df_anova.get().groupby(['ParentalEducation', 'TestPrep'])['MathScore'].mean().unstack()
            for prep in ['none', 'completed']:
                if prep in interaction_data.columns:
                    axes[1].plot(['Low', 'Medium', 'High'], interaction_data[prep], 
                               marker='o', label=f'Test Prep: {prep}')
            axes[1].set_xlabel('Parental Education Level')
            axes[1].set_ylabel('Mean Math Score')
            axes[1].set_title('Interaction Plot')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    @output
    @render.text
    @reactive.event(input.run_anova)
    def anova_results():
        df_full = df_anova.get()  # Always use full dataset for ANOVA
        
        # Perform ANOVA on FULL dataset
        formula = 'MathScore ~ C(ParentalEducation) + C(TestPrep) + C(ParentalEducation):C(TestPrep)'
        model = ols(formula, data=df_full).fit()
        anova_table = anova_lm(model, typ=2)
        
        result_text = "TWO-WAY ANOVA RESULTS (Full Dataset)\n"
        result_text += "=" * 60 + "\n\n"
        result_text += str(anova_table) + "\n\n"
        result_text += "INTERPRETATION:\n"
        result_text += "-" * 40 + "\n"
        
        for index, row in anova_table.iterrows():
            if index != 'Residual':
                effect = index.replace('C(', '').replace(')', '').replace(':', ' × ')
                p_val = row['PR(>F)']
                result_text += f"{effect}: {'SIGNIFICANT' if p_val < 0.05 else 'Not significant'} (p = {p_val:.4f})\n"
        
        # Add filtered data analysis if filters are applied
        if input.education_filter() != "All" or input.testprep_filter() != "All":
            result_text += "\n" + "=" * 60 + "\n"
            result_text += "FILTERED DATA SUMMARY\n"
            result_text += "-" * 40 + "\n"
            
            df_filtered = df_full.copy()
            if input.education_filter() != "All":
                df_filtered = df_filtered[df_filtered['ParentalEducation'] == input.education_filter()]
                result_text += f"Parental Education: {input.education_filter()}\n"
            if input.testprep_filter() != "All":
                df_filtered = df_filtered[df_filtered['TestPrep'] == input.testprep_filter()]
                result_text += f"Test Preparation: {input.testprep_filter()}\n"
            
            result_text += f"\nFiltered observations: {len(df_filtered)}\n"
            result_text += f"Mean: {df_filtered['MathScore'].mean():.2f}\n"
            result_text += f"Std Dev: {df_filtered['MathScore'].std():.2f}\n"
        
        # Add post-hoc tests on full dataset
        result_text += "\n" + "=" * 60 + "\n"
        result_text += "POST-HOC PAIRWISE COMPARISONS (Bonferroni corrected)\n"
        result_text += "-" * 40 + "\n"
        
        # Group data by parental education for pairwise comparisons
        edu_groups = []
        edu_labels = ['Low', 'Medium', 'High']
        for edu in edu_labels:
            if edu in df_full['ParentalEducation'].unique():
                edu_groups.append(df_full[df_full['ParentalEducation'] == edu]['MathScore'].values)
        
        alpha = 0.05
        n_comparisons = len(edu_groups) * (len(edu_groups) - 1) // 2
        bonferroni_alpha = alpha / n_comparisons if n_comparisons > 0 else alpha
        
        if len(edu_groups) >= 2:
            comparisons = []
            for i in range(len(edu_groups)):
                for j in range(i+1, len(edu_groups)):
                    comparisons.append((i, j, f'{edu_labels[i]} vs {edu_labels[j]}'))
            
            for i, j, label in comparisons:
                from scipy.stats import ttest_ind
                t_stat, p_val = ttest_ind(edu_groups[i], edu_groups[j])
                p_val_corrected = min(p_val * n_comparisons, 1.0)
                result_text += f"\n{label}:"
                result_text += f"\n  t = {t_stat:.4f}, p = {p_val:.4f}"
                result_text += f"\n  p (Bonferroni) = {p_val_corrected:.4f}"
                result_text += f" {'*' if p_val < bonferroni_alpha else ''}"
        
        # Add group means from full dataset
        result_text += "\n\n" + "=" * 60 + "\n"
        result_text += "GROUP MEANS (All Groups)\n"
        result_text += "-" * 40 + "\n"
        
        means = df_full.groupby(['ParentalEducation', 'TestPrep'])['MathScore'].agg(['mean', 'std', 'count'])
        result_text += "\n" + means.to_string()
        
        return result_text
    
    # Regression Analysis
    @output
    @render.plot
    @reactive.event(input.run_regression)
    def regression_plot():
        df = df_regression.get()
        
        if len(input.predictors()) == 0:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, 'Please select at least one predictor', 
                   ha='center', va='center')
            return fig
        
        # Fit model
        X = df[list(input.predictors())]
        y = df['math_score'] if 'math_score' in df.columns else df.get('FinalGrade', pd.Series())
        
        # Remove any NaN values
        mask = X.notna().all(axis=1) & y.notna()
        X = X[mask]
        y = y[mask]
        
        X_const = sm.add_constant(X)
        model = sm.OLS(y, X_const).fit()
        
        # Create diagnostic plot
        fig, ax = plt.subplots(figsize=(8, 6))
        
        if input.plot_type() == "Residuals vs Fitted":
            ax.scatter(model.fittedvalues, model.resid, alpha=0.6)
            ax.axhline(y=0, color='r', linestyle='--')
            ax.set_xlabel('Fitted Values')
            ax.set_ylabel('Residuals')
            ax.set_title('Residuals vs Fitted Values')
            
        elif input.plot_type() == "Q-Q Plot":
            stats.probplot(model.resid, dist="norm", plot=ax)
            ax.set_title('Normal Q-Q Plot')
            
        elif input.plot_type() == "Scale-Location":
            standardized_resid = model.resid / np.sqrt(model.mse_resid)
            ax.scatter(model.fittedvalues, np.sqrt(np.abs(standardized_resid)), alpha=0.6)
            ax.set_xlabel('Fitted Values')
            ax.set_ylabel('√|Standardized Residuals|')
            ax.set_title('Scale-Location Plot')
            
        else:  # Residuals Histogram
            ax.hist(model.resid, bins=20, edgecolor='black', alpha=0.7)
            ax.set_xlabel('Residuals')
            ax.set_ylabel('Frequency')
            ax.set_title('Distribution of Residuals')
        
        ax.grid(True, alpha=0.3)
        return fig
    
    @output
    @render.text
    @reactive.event(input.run_regression)
    def regression_results():
        df = df_regression.get()
        
        if len(input.predictors()) == 0:
            return "Please select at least one predictor"
        
        X = df[list(input.predictors())]
        y = df['math_score'] if 'math_score' in df.columns else df.get('FinalGrade', pd.Series())
        
        # Remove any NaN values
        mask = X.notna().all(axis=1) & y.notna()
        X = X[mask]
        y = y[mask]
        
        X_const = sm.add_constant(X)
        model = sm.OLS(y, X_const).fit()
        
        result_text = "LINEAR REGRESSION RESULTS\n"
        result_text += "=" * 60 + "\n\n"
        result_text += f"R-squared: {model.rsquared:.4f}\n"
        result_text += f"Adj. R-squared: {model.rsquared_adj:.4f}\n"
        result_text += f"F-statistic: {model.fvalue:.4f}\n"
        result_text += f"Prob (F-statistic): {model.f_pvalue:.4e}\n\n"
        result_text += "COEFFICIENTS:\n"
        result_text += "-" * 40 + "\n"
        
        for coef, value in model.params.items():
            p_val = model.pvalues[coef]
            result_text += f"{coef:15s}: {value:8.4f} (p = {p_val:.4f})\n"
        
        return result_text
    
    # Data Explorer
    @output
    @render.table
    def data_table():
        if input.dataset_choice() == "ANOVA Data":
            df = df_anova.get().head(input.n_rows())
        else:
            df = df_regression.get().head(input.n_rows())
        return df
    
    @output
    @render.text
    def data_summary():
        if not input.show_summary():
            return ""
        
        if input.dataset_choice() == "ANOVA Data":
            df = df_anova.get()
            summary = f"ANOVA Dataset Summary\n"
            summary += f"Total observations: {len(df)}\n"
            summary += f"Groups: {df.groupby(['Fertilizer', 'Water']).size().to_string()}\n"
        else:
            df = df_regression.get()
            summary = f"Regression Dataset Summary\n"
            summary += f"Total observations: {len(df)}\n\n"
            summary += df.describe().to_string()
        
        return summary
    
    # Bartlett Test
    @output
    @render.text
    def bartlett_test_output():
        df = df_anova.get()
        
        # Group data
        groups = []
        group_labels = []
        for edu in df['ParentalEducation'].unique():
            for prep in df['TestPrep'].unique():
                group_data = df[(df['ParentalEducation'] == edu) & 
                              (df['TestPrep'] == prep)]['MathScore'].values
                if len(group_data) > 0:
                    groups.append(group_data)
                    group_labels.append(f"{edu}-{prep}")
        
        # Manual Bartlett calculation
        k = len(groups)
        n_total = sum(len(g) for g in groups)
        
        variances = []
        sample_sizes = []
        
        for group in groups:
            n_i = len(group)
            if n_i > 1:
                group_mean = np.mean(group)
                variance = np.sum((group - group_mean)**2) / (n_i - 1)
                variances.append(variance)
                sample_sizes.append(n_i)
        
        pooled_variance = sum((n-1) * s2 for n, s2 in zip(sample_sizes, variances))
        pooled_variance /= (n_total - k)
        
        numerator = (n_total - k) * np.log(pooled_variance)
        numerator -= sum((n-1) * np.log(s2) for n, s2 in zip(sample_sizes, variances))
        
        denominator = 1 + (1/(3*(k-1))) * (sum(1/(n-1) for n in sample_sizes) - 1/(n_total-k))
        
        K_squared = numerator / denominator
        p_value = 1 - stats.chi2.cdf(K_squared, df=k-1)
        
        # Compare with scipy
        statistic_scipy, p_value_scipy = stats.bartlett(*groups)
        
        result = "BARTLETT TEST FOR HOMOGENEITY OF VARIANCES\n"
        result += "=" * 60 + "\n\n"
        result += "Manual Implementation:\n"
        result += f"  K² statistic: {K_squared:.4f}\n"
        result += f"  Degrees of freedom: {k-1}\n"
        result += f"  P-value: {p_value:.4f}\n\n"
        result += "SciPy Implementation (for validation):\n"
        result += f"  Test statistic: {statistic_scipy:.4f}\n"
        result += f"  P-value: {p_value_scipy:.4f}\n\n"
        result += f"Difference in statistics: {abs(K_squared - statistic_scipy):.6f}\n\n"
        result += f"Conclusion: {'Variances are homogeneous (fail to reject H0)' if p_value > 0.05 else 'Variances are not homogeneous (reject H0)'}\n"
        
        return result
    
    @output
    @render.plot
    def variance_comparison_plot():
        df = df_anova.get()
        
        # Calculate variances for each group
        variances = []
        labels = []
        
        for edu in df['ParentalEducation'].unique():
            for prep in df['TestPrep'].unique():
                group_data = df[(df['ParentalEducation'] == edu) & 
                              (df['TestPrep'] == prep)]['MathScore']
                if len(group_data) > 0:
                    variances.append(group_data.var())
                    labels.append(f"{edu}-{prep}")
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(range(len(variances)), variances, color='steelblue', edgecolor='black')
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45)
        ax.set_xlabel('Group')
        ax.set_ylabel('Variance')
        ax.set_title('Variance Comparison Across Groups')
        ax.axhline(y=np.mean(variances), color='r', linestyle='--', 
                  label=f'Mean Variance: {np.mean(variances):.2f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, var in zip(bars, variances):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{var:.1f}', ha='center', va='bottom')
        
        plt.tight_layout()
        return fig

# Create app
app = App(app_ui, server)