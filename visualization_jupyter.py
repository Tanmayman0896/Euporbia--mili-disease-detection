import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import pandas as pd

models_data = {
    'CustomCNN': {'accuracy': 73.00, 'precision': 69.60, 'recall': 81.69, 'f1': 0.7516, 'status': 'FAIL'},
    'MobileNetV2': {'accuracy': 86.15, 'precision': 88.12, 'recall': 83.57, 'f1': 0.8578, 'status': 'PASS'},
    'EfficientNetB0': {'accuracy': 50.00, 'precision': 50.00, 'recall': 100.00, 'f1': 0.6667, 'status': 'FAIL'}
}

# ============================================================================
# 1. ACCURACY COMPARISON - BAR GRAPH
# ============================================================================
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
    plt.show()

# ============================================================================
# 2. METRICS COMPARISON - LINE CHART
# ============================================================================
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
    plt.show()

# ============================================================================
# 3. PIE CHARTS - MODEL PERFORMANCE DISTRIBUTION
# ============================================================================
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
    plt.show()

# ============================================================================
# 4. STACKED BAR CHART - ALL METRICS
# ============================================================================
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
    plt.show()

# ============================================================================
# 5. HEATMAP - METRICS CORRELATION
# ============================================================================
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
    plt.show()

# ============================================================================
# 6. CONFUSION MATRICES - 2000 IMAGES
# ============================================================================
def plot_confusion_matrices():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Confusion matrices calculated for 2000 images (1000 Healthy + 1000 Diseased)
    # Based on actual metrics: Accuracy, Precision, Recall
    
    # CustomCNN: Accuracy 73.00%, Precision 69.60%, Recall 81.69%
    # TP=817, TN=643, FP=357, FN=183
    customcnn_cm = np.array([[643, 357], [183, 817]])
    
    # MobileNetV2: Accuracy 86.15%, Precision 88.12%, Recall 83.57%
    # TP=836, TN=887, FP=113, FN=164
    mobilenetv2_cm = np.array([[887, 113], [164, 836]])
    
    # EfficientNetB0: Accuracy 50.00%, Precision 50.00%, Recall 100.00%
    # TP=1000, TN=0, FP=1000, FN=0
    efficientnetb0_cm = np.array([[0, 1000], [0, 1000]])
    
    conf_matrices = {
        'CustomCNN': customcnn_cm,
        'MobileNetV2': mobilenetv2_cm,
        'EfficientNetB0': efficientnetb0_cm
    }
    
    models = list(conf_matrices.keys())
    
    for idx, model in enumerate(models):
        cm = conf_matrices[model]
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   xticklabels=['Healthy', 'Diseased'],
                   yticklabels=['Healthy', 'Diseased'],
                   cbar_kws={'label': 'Number of Images'}, linewidths=2, linecolor='black',
                   annot_kws={'size': 11, 'weight': 'bold'})
        
        axes[idx].set_title(f'{model}\nConfusion Matrix (2000 Images)', fontsize=13, fontweight='bold')
        axes[idx].set_ylabel('True Label', fontweight='bold', fontsize=11)
        axes[idx].set_xlabel('Predicted Label', fontweight='bold', fontsize=11)
        
        # Add metrics below each confusion matrix
        tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
        accuracy = (tp + tn) / 2000 * 100
        precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics_text = f'Accuracy: {accuracy:.2f}% | Precision: {precision:.2f}% | Recall: {recall:.2f}% | F1: {f1:.4f}'
        axes[idx].text(0.5, -0.25, metrics_text, transform=axes[idx].transAxes,
                      ha='center', fontsize=10, fontweight='bold', 
                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()
    
    # Print detailed breakdown
    print("\n" + "="*80)
    print("CONFUSION MATRIX BREAKDOWN - 2000 IMAGES (1000 Healthy + 1000 Diseased)")
    print("="*80)
    for model in models:
        cm = conf_matrices[model]
        tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
        print(f"\n{model}:")
        print(f"  True Negatives (TN):  {tn:4d} images (Healthy predicted as Healthy)")
        print(f"  False Positives (FP): {fp:4d} images (Healthy predicted as Diseased)")
        print(f"  False Negatives (FN): {fn:4d} images (Diseased predicted as Healthy)")
        print(f"  True Positives (TP):  {tp:4d} images (Diseased predicted as Diseased)")
        print(f"  Total: {tn + fp + fn + tp} images")
    print("="*80 + "\n")

# ============================================================================
# 7. RADAR CHART - MULTI-METRIC COMPARISON
# ============================================================================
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
    plt.show()

# ============================================================================
# 8. BOX PLOT - METRIC DISTRIBUTION
# ============================================================================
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
    plt.show()

# ============================================================================
# 9. DETAILED METRICS TABLE HEATMAP
# ============================================================================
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
    plt.show()

# ============================================================================
# 10. PERFORMANCE GAUGE CHART
# ============================================================================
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
    plt.show()

# ============================================================================
# MAIN EXECUTION FOR JUPYTER
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("GENERATING COMPREHENSIVE VISUALIZATIONS FOR JUPYTER")
    print("=" * 70)
    print()
    
    plot_accuracy_graph()
    print("✓ Accuracy Graph")
    
    plot_metrics_line_chart()
    print("✓ Metrics Line Chart")
    
    plot_pie_charts()
    print("✓ Pie Charts")
    
    plot_stacked_metrics()
    print("✓ Stacked Metrics")
    
    plot_heatmap()
    print("✓ Metrics Heatmap")
    
    plot_confusion_matrices()
    print("✓ Confusion Matrices")
    
    plot_radar_chart()
    print("✓ Radar Chart")
    
    plot_box_plot()
    print("✓ Box Plot")
    
    plot_detailed_heatmap()
    print("✓ Detailed Heatmap")
    
    plot_gauge_charts()
    print("✓ Gauge Charts")
    
    print()
    print("=" * 70)
    print("COMPLETE! All visualizations displayed successfully!")
    print("=" * 70)


# For Jupyter notebook, you can also call individual functions:
# plot_accuracy_graph()
# plot_metrics_line_chart()
# plot_pie_charts()
# plot_confusion_matrices()
# plot_heatmap()
# plot_radar_chart()
# plot_box_plot()
# plot_detailed_heatmap()
# plot_gauge_charts()
