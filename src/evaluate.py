import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix

sns.set_theme(style='whitegrid', palette='muted')


def plot_regression_results(results: dict, title: str = 'Regression comparison', save_path: str = None):
    names = [k for k in results if k != 'pipeline']
    rmse_vals = [results[k]['RMSE'] for k in names]
    r2_vals   = [results[k]['R2']   for k in names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].barh(names, rmse_vals, edgecolor='black')
    axes[0].set_title('RMSE (lower is better)')
    axes[0].set_xlabel('RMSE')

    axes[1].barh(names, r2_vals, edgecolor='black')
    axes[1].set_title('R² (higher is better)')
    axes[1].set_xlabel('R²')

    fig.suptitle(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_confusion_matrices(clf_results: dict, y_test, save_dir: str = '../results/figures/'):
    n = len(clf_results)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, clf_results.items()):
        if 'y_pred' not in res:
            continue
        cm = confusion_matrix(y_test, res['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', ax=ax, cbar=False,
                    xticklabels=['Fail', 'Pass'], yticklabels=['Fail', 'Pass'])
        ax.set_title(name)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
    plt.tight_layout()
    if save_dir:
        plt.savefig(f'{save_dir}confusion_matrices.png', dpi=150)
    plt.show()


def plot_confusion_matrix_single(y_test, y_pred, model_name: str, save_path: str = None):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cbar=False)
    plt.title(f'Confusion matrix — {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_feature_importance(pipeline, X_train, top_n: int = 20, save_path: str = None):
    model = pipeline.named_steps['model']
    if not hasattr(model, 'feature_importances_'):
        print('Model does not expose feature_importances_')
        return

    pre = pipeline.named_steps['pre']
    feature_names = pre.get_feature_names_out()
    importances = model.feature_importances_

    df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    df = df.sort_values('importance', ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    plt.barh(df['feature'][::-1].values, df['importance'][::-1].values, edgecolor='black')
    plt.title(f'Top {top_n} Feature Importances (Random Forest)')
    plt.xlabel('Importance')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def comparison_table(regression_results: dict) -> pd.DataFrame:
    rows = []
    for name, res in regression_results.items():
        if name == 'pipeline':
            continue
        rows.append({
            'Model': name,
            'RMSE':  round(res.get('RMSE', np.nan), 3),
            'MAE':   round(res.get('MAE', np.nan), 3),
            'R2':    round(res.get('R2', np.nan), 3),
            'CV_RMSE': f"{res.get('CV_RMSE_mean', np.nan):.3f} ± {res.get('CV_RMSE_std', np.nan):.3f}",
        })
    return pd.DataFrame(rows).set_index('Model')
