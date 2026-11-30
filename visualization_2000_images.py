import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd

models_data = {
    'CustomCNN': {'accuracy': 73.00, 'precision': 69.60, 'recall': 81.69, 'f1': 0.7516, 'status': 'FAIL'},
    'MobileNetV2': {'accuracy': 86.15, 'precision': 88.12, 'recall': 83.57, 'f1': 0.8578, 'status': 'PASS'},
    'EfficientNetB0': {'accuracy': 50.00, 'precision': 50.00, 'recall': 100.00, 'f1': 0.6667, 'status': 'FAIL'}
}

total_images = 2000
healthy_images = 1000
diseased_images = 1000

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
                f'{acc:.2f}%\n({int(acc*20)} images)', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Model Accuracy Comparison (2000 Images)', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_metrics_line_chart():
    fig, ax = plt.subplots(figsize=(12, 6))
    
    models = list(models_data.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    
    for metric in metrics:
        values = [models_data[m][metric] for m in models]
        ax.plot(models, values, marker='o', linewidth=2.5, markersize=10, label=metric.capitalize())
    
    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Model Metrics Comparison - Line Chart (2000 Images)', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_pie_charts():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    models = list(models_data.keys())
    
    for idx, model in enumerate(models):
        accuracy = models_data[model]['accuracy']
        correct_images = int(accuracy * 20)
        incorrect_images = 2000 - correct_images
        
        data = [correct_images, incorrect_images]
        labels = [f'Correct\n({correct_images})', f'Incorrect\n({incorrect_images})']
        colors = ['#2ecc71', '#e74c3c']
        
        axes[idx].pie(data, labels=labels, autopct='%1.1f%%', 
                     colors=colors, startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
        axes[idx].set_title(f'{model}\nAccuracy Distribution (2000 Images)', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()

def plot_stacked_metrics():
    fig, ax = plt.subplots(figsize=(12, 6))
    
    models = list(models_data.keys())
    
    precision_count = [int(models_data[m]['precision'] * 20) for m in models]
    recall_count = [int(models_data[m]['recall'] * 20) for m in models]
    f1_count = [int(models_data[m]['f1'] * 2000) for m in models]
    
    x = np.arange(len(models))
    width = 0.6
    
    bars1 = ax.bar(x, precision_count, width, label='Precision (Images)', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x, recall_count, width, bottom=precision_count, label='Recall (Images)', color='#e74c3c', alpha=0.8)
    bars3 = ax.bar(x, f1_count, width, bottom=np.array(precision_count)+np.array(recall_count), 
                   label='F1-Score (Images)', color='#f39c12', alpha=0.8)
    
    ax.set_ylabel('Number of Images', fontsize=12, fontweight='bold')
    ax.set_title('Stacked Metrics Comparison (2000 Images)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_heatmap():
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = list(models_data.keys())
    
    data_matrix = []
    labels_right = []
    
    for model in models:
        accuracy = models_data[model]['accuracy']
        precision = models_data[model]['precision']
        recall = models_data[model]['recall']
        f1 = models_data[model]['f1'] * 100
        
        correct = int(accuracy * 20)
        precision_images = int(precision * 20)
        recall_images = int(recall * 20)
        f1_images = int(f1 * 20)
        
        data_matrix.append([accuracy, precision, recall, f1])
        labels_right.append(f'{correct}\n{precision_images}\n{recall_images}\n{f1_images}')
    
    data_matrix = np.array(data_matrix)
    
    sns.heatmap(data_matrix.T, annot=True, fmt='.2f', cmap='RdYlGn', 
                xticklabels=models, yticklabels=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                cbar_kws={'label': 'Score (%)'}, ax=ax, linewidths=1, linecolor='black')
    
    ax.set_title('Model Metrics Heatmap (2000 Images)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_confusion_matrices():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    customcnn_cm = np.array([[643, 357], [183, 817]])
    mobilenetv2_cm = np.array([[887, 113], [164, 836]])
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
                   annot_kws={'size': 12, 'weight': 'bold'})
        
        axes[idx].set_title(f'{model}\nConfusion Matrix (2000 Images Total)', fontsize=13, fontweight='bold')
        axes[idx].set_ylabel('True Label', fontweight='bold', fontsize=11)
        axes[idx].set_xlabel('Predicted Label', fontweight='bold', fontsize=11)
        
        tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
        accuracy = (tp + tn) / 2000 * 100
        precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics_text = f'Acc: {accuracy:.2f}% | Prec: {precision:.2f}% | Rec: {recall:.2f}% | F1: {f1:.4f}'
        axes[idx].text(0.5, -0.22, metrics_text, transform=axes[idx].transAxes,
                      ha='center', fontsize=10, fontweight='bold', 
                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*90)
    print("CONFUSION MATRIX BREAKDOWN - 2000 IMAGES (1000 Healthy + 1000 Diseased)")
    print("="*90)
    for model in models:
        cm = conf_matrices[model]
        tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
        print(f"\n{model}:")
        print(f"  True Negatives (TN):  {tn:4d} images (Healthy predicted as Healthy)")
        print(f"  False Positives (FP): {fp:4d} images (Healthy predicted as Diseased)")
        print(f"  False Negatives (FN): {fn:4d} images (Diseased predicted as Healthy)")
        print(f"  True Positives (TP):  {tp:4d} images (Diseased predicted as Diseased)")
        print(f"  Total: {tn + fp + fn + tp} images")
    print("="*90 + "\n")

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
    ax.set_title('Model Performance - Radar Chart (2000 Images)', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.grid(True)
    
    plt.tight_layout()
    plt.show()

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
    ax.set_title('Metrics Distribution - Box Plot (2000 Images)', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_detailed_heatmap():
    fig, ax = plt.subplots(figsize=(11, 5))
    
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
    
    ax.set_title('Detailed Metrics Heatmap - Color-Coded (2000 Images)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Models', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()

def plot_gauge_charts():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    models = list(models_data.keys())
    
    for idx, model in enumerate(models):
        ax = axes[idx]
        accuracy = models_data[model]['accuracy']
        correct_count = int(accuracy * 20)
        
        theta = np.linspace(np.pi, 2*np.pi, 100)
        r = np.ones(100)
        
        ax.bar(theta[:33], r[:33], width=0.1, color='#e74c3c', alpha=0.6)
        ax.bar(theta[33:66], r[33:66], width=0.1, color='#f39c12', alpha=0.6)
        ax.bar(theta[66:], r[66:], width=0.1, color='#2ecc71', alpha=0.6)
        
        needle_angle = np.pi + (accuracy / 100) * np.pi
        ax.plot([needle_angle, needle_angle], [0, 1], 'k-', linewidth=3)
        ax.plot(needle_angle, 1, 'ko', markersize=10)
        
        ax.set_ylim(0, 1.2)
        ax.set_xlim(np.pi - 0.5, 2*np.pi + 0.5)
        ax.set_aspect('equal')
        ax.axis('off')
        
        ax.text(1.5*np.pi, -0.3, f'{accuracy:.2f}%\n({correct_count} correct)', 
               ha='center', fontsize=12, fontweight='bold')
        ax.set_title(f'{model}\nAccuracy Gauge (2000 Images)', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()

def plot_image_count_chart():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    models = list(models_data.keys())
    
    for idx, model in enumerate(models):
        accuracy = models_data[model]['accuracy']
        correct = int(accuracy * 20)
        incorrect = 2000 - correct
        
        categories = ['Correct\nPredictions', 'Incorrect\nPredictions']
        values = [correct, incorrect]
        colors = ['#2ecc71', '#e74c3c']
        
        bars = axes[idx].bar(categories, values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        
        for bar, val in zip(bars, values):
            height = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                    f'{val}\nimages', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        axes[idx].set_ylabel('Number of Images', fontsize=11, fontweight='bold')
        axes[idx].set_title(f'{model}\n({accuracy:.2f}% Accuracy)', fontsize=12, fontweight='bold')
        axes[idx].set_ylim(0, 2200)
        axes[idx].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_class_distribution():
    fig, ax = plt.subplots(figsize=(12, 6))
    
    models = list(models_data.keys())
    
    customcnn_cm = np.array([[643, 357], [183, 817]])
    mobilenetv2_cm = np.array([[887, 113], [164, 836]])
    efficientnetb0_cm = np.array([[0, 1000], [0, 1000]])
    
    conf_matrices = [customcnn_cm, mobilenetv2_cm, efficientnetb0_cm]
    
    x = np.arange(len(models))
    width = 0.35
    
    healthy_correct = [conf_matrices[i][0, 0] for i in range(len(models))]
    diseased_correct = [conf_matrices[i][1, 1] for i in range(len(models))]
    
    bars1 = ax.bar(x - width/2, healthy_correct, width, label='Healthy Images Correct', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, diseased_correct, width, label='Diseased Images Correct', color='#e74c3c', alpha=0.8)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel('Number of Correct Predictions', fontsize=12, fontweight='bold')
    ax.set_title('Correct Predictions by Class (2000 Images)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    print("=" * 80)
    print("GENERATING COMPREHENSIVE VISUALIZATIONS FOR 2000 IMAGES")
    print("=" * 80)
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
    print("✓ Confusion Matrices (2000 Images)")
    
    plot_radar_chart()
    print("✓ Radar Chart")
    
    plot_box_plot()
    print("✓ Box Plot")
    
    plot_detailed_heatmap()
    print("✓ Detailed Heatmap")
    
    plot_gauge_charts()
    print("✓ Gauge Charts")
    
    plot_image_count_chart()
    print("✓ Image Count Chart")
    
    plot_class_distribution()
    print("✓ Class Distribution Chart")
    
    print()
    print("=" * 80)
    print("COMPLETE! All visualizations for 2000 images displayed successfully!")
    print("=" * 80)
