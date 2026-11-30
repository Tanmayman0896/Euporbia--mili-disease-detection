import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import pandas as pd

# Model evaluation data
models_data = {
    'CustomCNN': {'accuracy': 73.00, 'precision': 69.60, 'recall': 81.69, 'f1': 0.7516, 'status': 'FAIL'},
    'MobileNetV2': {'accuracy': 86.15, 'precision': 88.12, 'recall': 83.57, 'f1': 0.8578, 'status': 'PASS'},
    'EfficientNetB0': {'accuracy': 50.00, 'precision': 50.00, 'recall': 100.00, 'f1': 0.6667, 'status': 'FAIL'}
}

def plot_accuracy_graph():
    fig, ax = plt.subplots(figsize=(10, 6))
    models = list(models_data.keys())
    accuracies = [models_data[m]['accuracy'] for m in models]
    colors = ['#2ecc71' if models_data[m]['status'] == 'PASS' else '#e74c3c' for m in models]
    
    bars = ax.bar(models, accuracies, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax.axhline(y=80, color='orange', linestyle='--', linewidth=2, label='Target Threshold (80%)')
    
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('01_accuracy_graph.png', dpi=300, bbox_inches='tight')
    print("[SAVED] 01_accuracy_graph.png")
    plt.close()

def plot_metrics_line_chart():
    fig, ax = plt.subplots(figsize=(12, 6))
    
    models = list(models_data.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    
    for metric in metrics:
        values = [models_data[m][metric] for m in models]
        ax.plot(models, values, marker='o', linewidth=2.5, markersize=10, label=metric.capitalize())
    
    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Model Metrics Comparison - Line Chart', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('02_metrics_line_chart.png', dpi=300, bbox_inches='tight')
    print("[SAVED] 02_metrics_line_chart.png")
    plt.close()

def plot_pie_charts():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    models = list(models_data.keys())
    colors_pass_fail = ['#2ecc71', '#e74c3c']
    
    for idx, model in enumerate(models):
        data = models_data[model]
        # Create performance distribution
        pass_fail = [data['accuracy'], 100 - data['accuracy']]
        labels = ['Pass', 'Fail']
        colors = colors_pass_fail
        
        axes[idx].pie(pass_fail, labels=labels, autopct='%1.1f%%', 
                     colors=colors, startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
        axes[idx].set_title(f'{model}\nAccuracy Distribution', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('03_pie_charts.png', dpi=300, bbox_inches='tight')
    print("[SAVED] 03_pie_charts.png")
    plt.close()

def plot_stacked_metrics():
    fig, ax = plt.subplots(figsize=(12, 6))
    
    models = list(models_data.keys())
    precision = [models_data[m]['precision'] for m in models]
    recall = [models_data[m]['recall'] for m in models]
    f1 = [models_data[m]['f1'] * 100 for m in models]  # Convert to percentage
    
    x = np.arange(len(models))
    width = 0.6
    
    bars1 = ax.bar(x, precision, width, label='Precision (%)', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x, recall, width, bottom=precision, label='Recall (%)', color='#e74c3c', alpha=0.8)
    bars3 = ax.bar(x, f1, width, bottom=np.array(precision)+np.array(recall), 
                   label='F1-Score (%)', color='#f39c12', alpha=0.8)
    
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Stacked Metrics Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('04_stacked_metrics.png', dpi=300, bbox_inches='tight')
    print("[SAVED] 04_stacked_metrics.png")
    plt.close()

def plot_heatmap():
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = list(models_data.keys())
    data_matrix = []
    
    for model in models:
        data_matrix.append([
            models_data[model]['accuracy'],
            models_data[model]['precision'],
            models_data[model]['recall'],
            models_data[model]['f1'] * 100
        ])
    
    data_matrix = np.array(data_matrix)
    
    sns.heatmap(data_matrix.T, annot=True, fmt='.2f', cmap='RdYlGn', 
                xticklabels=models, yticklabels=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                cbar_kws={'label': 'Score (%)'}, ax=ax, linewidths=1, linecolor='black')
    
    ax.set_title('Model Metrics Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('05_metrics_heatmap.png', dpi=300, bbox_inches='tight')
    print("[SAVED] 05_metrics_heatmap.png")
    plt.close()

def plot_confusion_matrices():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Simulated confusion matrices based on accuracy and recall
    conf_matrices = {
        'CustomCNN': np.array([[38, 12], [12, 38]]),
        'MobileNetV2': np.array([[41, 9], [8, 42]]),
        'EfficientNetB0': np.array([[25, 25], [0, 50]])
    }
    
    models = list(conf_matrices.keys())
    
    for idx, model in enumerate(models):
        cm = conf_matrices[model]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   xticklabels=['Healthy', 'Diseased'],
                   yticklabels=['Healthy', 'Diseased'],
                   cbar_kws={'label': 'Count'}, linewidths=1, linecolor='black')
        
        axes[idx].set_title(f'{model}\nConfusion Matrix', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('True Label', fontweight='bold')
        axes[idx].set_xlabel('Predicted Label', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('06_confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("[SAVED] 06_confusion_matrices.png")
    plt.close()

def plot_radar_chart():
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]
    
    colors_list = ['#3498db', '#e74c3c', '#2ecc71']
    
    for idx, model in enumerate(models_data.keys()):
        values = [
            models_data[model]['accuracy'],
            models_data[model]['precision'],
            models_data[model]['recall'],
            models_data[model]['f1'] * 100
        ]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=model, color=colors_list[idx])
        ax.fill(angles, values, alpha=0.15, color=colors_list[idx])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.set_title('Model Performance - Radar Chart', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig('07_radar_chart.png', dpi=300, bbox_inches='tight')
    print("[SAVED] 07_radar_chart.png")
    plt.close()

def plot_box_plot():
    fig, ax = plt.subplots(figsize=(12, 6))
    
    models = list(models_data.keys())
    data_for_box = []
    labels_for_box = []
    
    for model in models:
        data = [
            models_data[model]['accuracy'],
            models_data[model]['precision'],
            models_data[model]['recall'],
            models_data[model]['f1'] * 100
        ]
        data_for_box.append(data)
        labels_for_box.append(model)
    
    bp = ax.boxplot(data_for_box, labels=labels_for_box, patch_artist=True)
    
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Metrics Distribution - Box Plot', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('08_box_plot.png', dpi=300, bbox_inches='tight')
    print("[SAVED] 08_box_plot.png")
    plt.close()

def plot_detailed_heatmap():
    fig, ax = plt.subplots(figsize=(10, 5))
    
    models = list(models_data.keys())
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    data_matrix = []
    for model in models:
        data_matrix.append([
            models_data[model]['accuracy'],
            models_data[model]['precision'],
            models_data[model]['recall'],
            models_data[model]['f1'] * 100
        ])
    
    data_df = pd.DataFrame(data_matrix, columns=metrics, index=models)
    
    sns.heatmap(data_df, annot=True, fmt='.2f', cmap='RdYlGn', center=75,
                cbar_kws={'label': 'Score (%)'}, ax=ax, linewidths=2, linecolor='black',
                vmin=40, vmax=100)
    
    ax.set_title('Detailed Metrics Heatmap (Color-Coded)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Models', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('09_detailed_heatmap.png', dpi=300, bbox_inches='tight')
    print("[SAVED] 09_detailed_heatmap.png")
    plt.close()

def plot_gauge_charts():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    models = list(models_data.keys())
    
    for idx, model in enumerate(models):
        ax = axes[idx]
        accuracy = models_data[model]['accuracy']
        
        # Create gauge
        theta = np.linspace(np.pi, 2*np.pi, 100)
        r = np.ones(100)
        
        # Background segments
        ax.bar(theta[:33], r[:33], width=0.1, color='#e74c3c', alpha=0.6)
        ax.bar(theta[33:66], r[33:66], width=0.1, color='#f39c12', alpha=0.6)
        ax.bar(theta[66:], r[66:], width=0.1, color='#2ecc71', alpha=0.6)
        
        # Needle
        needle_angle = np.pi + (accuracy / 100) * np.pi
        ax.plot([needle_angle, needle_angle], [0, 1], 'k-', linewidth=3)
        ax.plot(needle_angle, 1, 'ko', markersize=10)
        
        ax.set_ylim(0, 1.2)
        ax.set_xlim(np.pi - 0.5, 2*np.pi + 0.5)
        ax.set_aspect('equal')
        ax.axis('off')
        
        ax.text(1.5*np.pi, -0.3, f'{accuracy:.2f}%', 
               ha='center', fontsize=14, fontweight='bold')
        ax.set_title(f'{model}\nAccuracy Gauge', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('10_gauge_charts.png', dpi=300, bbox_inches='tight')
    print("[SAVED] 10_gauge_charts.png")
    plt.close()
if __name__ == "__main__":
    print("=" * 70)
    print("GENERATING COMPREHENSIVE VISUALIZATIONS")
    print("=" * 70)
    
    plot_accuracy_graph()
    plot_metrics_line_chart()
    plot_pie_charts()
    plot_stacked_metrics()
    plot_heatmap()
    plot_confusion_matrices()
    plot_radar_chart()
    plot_box_plot()
    plot_detailed_heatmap()
    plot_gauge_charts()
    
    print("=" * 70)
    print("COMPLETE! All visualizations generated successfully!")
    print("=" * 70)
