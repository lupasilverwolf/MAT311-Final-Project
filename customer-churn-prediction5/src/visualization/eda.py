import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def plot_eda(df: pd.DataFrame) -> None:
    """Create exploratory plots."""
    sns.countplot(x='Churn', data=df)
    plt.title('Chrun Distribution')
    plt.show()

    sns.countplot(x='Age', data=df)
    plt.title('Age Distribution')
    plt.show()

    sns.countplot(x='Gender', data=df)
    plt.title('Gender Distribution')
    plt.show()

    # Bivariate visualizations colored by fraud
    sns.countplot(data=df, x='Support Calls', hue='Churn', palette=['green', 'red'])
    plt.title('Support Calls vs Churn')
    plt.xlabel('Support Calls')
    plt.ylabel('Count')
    plt.legend(title='Churn', labels=['Churn', 'No Churn'])
    plt.show()

