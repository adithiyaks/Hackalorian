#!/usr/bin/env python3
"""
Model Evaluation Pipeline for Hackathon Challenge
Implements comprehensive evaluation following the exact task order specified.
"""

import os
import sys
import time
import json
import random
import warnings
from datetime import datetime
from pathlib import Path
import base64
from io import BytesIO

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageFilter
import cv2
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    roc_curve, auc, precision_recall_curve, average_precision_score,
    brier_score_loss, classification_report
)
from sklearn.calibration import calibration_curve
from sklearn.utils import resample
from scipy import stats
from scipy.ndimage import gaussian_filter
import psutil
from tqdm import tqdm
from jinja2 import Template

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

class ModelEvaluator:
    def __init__(self, dataset_path='dataset', model_path='model.h5', random_seed=42):
        """Initialize the evaluator with paths and random seed."""
        self.dataset_path = Path(dataset_path)
        self.model_path = Path(model_path)
        self.random_seed = random_seed
        self.report_data = {}
        self.images_data = []
        self.labels_data = []
        self.class_names = []
        self.model = None
        self.test_indices = None
        self.train_indices = None
        
        # Set all random seeds for reproducibility
        random.seed(random_seed)
        np.random.seed(random_seed)
        tf.random.set_seed(random_seed)
        
        print(f"Initialized ModelEvaluator with seed: {random_seed}")
    
    def task_1_environment_snapshot(self):
        """Task 1: Record environment details."""
        print("Task 1: Recording environment snapshot...")
        
        env_info = {
            'python_version': sys.version,
            'tensorflow_version': tf.__version__,
            'numpy_version': np.__version__,
            'pandas_version': pd.__version__,
            'opencv_version': cv2.__version__,
            'random_seed': self.random_seed,
            'timestamp': datetime.now().isoformat()
        }
        
        self.report_data['environment'] = env_info
        print(f"Environment snapshot recorded with seed: {self.random_seed}")
    
    def task_2_data_list_and_counts(self):
        """Task 2: Load dataset and create class count table."""
        print("Task 2: Loading dataset and counting classes...")
        
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset path {self.dataset_path} not found")
        
        class_counts = {}
        all_images = []
        all_labels = []
        
        # Scan dataset directory structure
        for class_dir in self.dataset_path.iterdir():
            if class_dir.is_dir():
                class_name = class_dir.name
                image_files = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.jpeg')) + list(class_dir.glob('*.png'))
                class_counts[class_name] = len(image_files)
                
                for img_path in image_files:
                    all_images.append(str(img_path))
                    all_labels.append(class_name)
        
        self.class_names = sorted(list(class_counts.keys()))
        self.images_data = all_images
        self.labels_data = all_labels
        
        # Create class count table
        class_df = pd.DataFrame(list(class_counts.items()), columns=['Class', 'Count'])
        class_df = class_df.sort_values('Class')
        
        self.report_data['dataset_summary'] = {
            'class_counts': class_df.to_dict('records'),
            'total_images': len(all_images),
            'num_classes': len(self.class_names)
        }
        
        print(f"Found {len(self.class_names)} classes with {len(all_images)} total images")
    
    def task_3_data_split(self):
        """Task 3: Split data for baseline training."""
        print("Task 3: Splitting data for baseline...")
        
        # Convert labels to indices
        label_to_idx = {label: idx for idx, label in enumerate(self.class_names)}
        y = [label_to_idx[label] for label in self.labels_data]
        
        # Stratified split
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=self.random_seed)
        train_idx, test_idx = next(sss.split(self.images_data, y))
        
        self.train_indices = train_idx
        self.test_indices = test_idx
        
        split_info = {
            'train_size': len(train_idx),
            'test_size': len(test_idx),
            'split_ratio': 0.8,
            'split_seed': self.random_seed
        }
        
        self.report_data['data_split'] = split_info
        print(f"Split: {len(train_idx)} train, {len(test_idx)} test samples")
    
    def task_4_load_model(self):
        """Task 4: Load the Keras model."""
        print("Task 4: Loading model...")
        
        try:
            self.model = keras.models.load_model(self.model_path)
            model_info = {
                'status': 'success',
                'input_shape': str(self.model.input_shape),
                'output_shape': str(self.model.output_shape),
                'total_params': self.model.count_params()
            }
            print(f"Model loaded successfully. Input shape: {self.model.input_shape}")
        except Exception as e:
            model_info = {
                'status': 'failed',
                'error': str(e)
            }
            print(f"Model loading failed: {e}")
            return False
        
        self.report_data['model_info'] = model_info
        return True
    
    def preprocess_image(self, img_path, target_size=(224, 224)):
        """Preprocess image for model input."""
        try:
            img = Image.open(img_path).convert('RGB')
            img = img.resize(target_size)
            img_array = np.array(img) / 255.0  
            return img_array
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            return None
    
    def task_5_preprocessing(self):
        """Task 5: Document preprocessing steps."""
        print("Task 5: Setting up preprocessing...")
        
        # Determine target size from model input shape
        input_shape = self.model.input_shape
        target_size = (input_shape[1], input_shape[2]) if len(input_shape) > 3 else (224, 224)
        
        preprocessing_info = {
            'target_size': target_size,
            'normalization': 'Divide by 255.0 (scale to [0,1])',
            'color_mode': 'RGB',
            'resize_method': 'PIL.Image.resize'
        }
        
        self.report_data['preprocessing'] = preprocessing_info
        print(f"Preprocessing: resize to {target_size}, normalize to [0,1]")
    
    def task_6_model_inference(self):
        """Task 6: Run inference on test set."""
        print("Task 6: Running model inference...")
        
        # Get test data
        test_images = [self.images_data[i] for i in self.test_indices]
        test_labels = [self.labels_data[i] for i in self.test_indices]
        
        # Preprocess test images
        X_test = []
        y_test = []
        label_to_idx = {label: idx for idx, label in enumerate(self.class_names)}
        
        print("Preprocessing test images...")
        for img_path, label in tqdm(zip(test_images, test_labels), total=len(test_images)):
            img = self.preprocess_image(img_path)
            if img is not None:
                X_test.append(img)
                y_test.append(label_to_idx[label])
        
        X_test = np.array(X_test)
        y_test = np.array(y_test)
        
        # Run inference
        print("Running inference...")
        y_pred_proba = self.model.predict(X_test, batch_size=32, verbose=1)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        self.X_test = X_test
        self.y_test = y_test
        self.y_pred = y_pred
        self.y_pred_proba = y_pred_proba
        
        print(f"Inference completed on {len(X_test)} test samples")
    
    def task_7_primary_metrics(self):
        """Task 7: Compute primary metrics and per-class metrics."""
        print("Task 7: Computing primary metrics...")
        
        # Overall accuracy
        accuracy = accuracy_score(self.y_test, self.y_pred)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            self.y_test, self.y_pred, average=None, labels=range(len(self.class_names))
        )
        
        # Macro and micro averages
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            self.y_test, self.y_pred, average='macro'
        )
        micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
            self.y_test, self.y_pred, average='micro'
        )
        
        # Create metrics table
        metrics_data = []
        for i, class_name in enumerate(self.class_names):
            metrics_data.append({
                'Class': class_name,
                'Precision': f"{precision[i]:.4f}",
                'Recall': f"{recall[i]:.4f}",
                'F1-Score': f"{f1[i]:.4f}",
                'Support': int(support[i])
            })
        
        # Add averages
        metrics_data.append({
            'Class': 'Macro Average',
            'Precision': f"{macro_precision:.4f}",
            'Recall': f"{macro_recall:.4f}",
            'F1-Score': f"{macro_f1:.4f}",
            'Support': len(self.y_test)
        })
        
        metrics_data.append({
            'Class': 'Micro Average',
            'Precision': f"{micro_precision:.4f}",
            'Recall': f"{micro_recall:.4f}",
            'F1-Score': f"{micro_f1:.4f}",
            'Support': len(self.y_test)
        })
        
        self.report_data['primary_metrics'] = {
            'overall_accuracy': f"{accuracy:.4f}",
            'metrics_table': metrics_data
        }
        
        print(f"Overall accuracy: {accuracy:.4f}")
    
    def task_8_confusion_matrix_roc(self):
        """Task 8: Create confusion matrix and ROC curves."""
        print("Task 8: Creating confusion matrix and ROC curves...")
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, self.y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        # Save confusion matrix
        cm_buffer = BytesIO()
        plt.savefig(cm_buffer, format='png', dpi=150, bbox_inches='tight')
        cm_buffer.seek(0)
        cm_base64 = base64.b64encode(cm_buffer.getvalue()).decode()
        plt.close()
        
        # ROC Curves
        plt.figure(figsize=(12, 8))
        roc_auc_scores = []
        
        for i in range(len(self.class_names)):
            # One-vs-rest approach
            y_true_binary = (self.y_test == i).astype(int)
            y_score = self.y_pred_proba[:, i]
            
            fpr, tpr, _ = roc_curve(y_true_binary, y_score)
            roc_auc = auc(fpr, tpr)
            roc_auc_scores.append(roc_auc)
            
            plt.plot(fpr, tpr, label=f'{self.class_names[i]} (AUC = {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves (One-vs-Rest)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Save ROC curves
        roc_buffer = BytesIO()
        plt.savefig(roc_buffer, format='png', dpi=150, bbox_inches='tight')
        roc_buffer.seek(0)
        roc_base64 = base64.b64encode(roc_buffer.getvalue()).decode()
        plt.close()
        
        self.report_data['confusion_matrix'] = {
            'image': cm_base64,
            'matrix_data': cm.tolist()
        }
        
        self.report_data['roc_curves'] = {
            'image': roc_base64,
            'auc_scores': [f"{score:.4f}" for score in roc_auc_scores],
            'macro_auc': f"{np.mean(roc_auc_scores):.4f}"
        }
        
        print(f"Confusion matrix and ROC curves created. Macro AUC: {np.mean(roc_auc_scores):.4f}")
    
    def task_9_bootstrap_confidence_intervals(self):
        """Task 9: Compute bootstrap confidence intervals."""
        print("Task 9: Computing bootstrap confidence intervals...")
        
        n_bootstrap = 1000
        bootstrap_accuracies = []
        
        for _ in range(n_bootstrap):
            # Bootstrap sample
            indices = np.random.choice(len(self.y_test), size=len(self.y_test), replace=True)
            y_true_boot = self.y_test[indices]
            y_pred_boot = self.y_pred[indices]
            
            acc = accuracy_score(y_true_boot, y_pred_boot)
            bootstrap_accuracies.append(acc)
        
        bootstrap_accuracies = np.array(bootstrap_accuracies)
        ci_lower = np.percentile(bootstrap_accuracies, 2.5)
        ci_upper = np.percentile(bootstrap_accuracies, 97.5)
        
        self.report_data['bootstrap_ci'] = {
            'metric': 'Accuracy',
            'mean': f"{np.mean(bootstrap_accuracies):.4f}",
            'ci_lower': f"{ci_lower:.4f}",
            'ci_upper': f"{ci_upper:.4f}",
            'n_bootstrap': n_bootstrap
        }
        
        print(f"Bootstrap CI for accuracy: [{ci_lower:.4f}, {ci_upper:.4f}]")
    
    def task_10_baseline_comparison(self):
        """Task 10: Train baseline model and compare."""
        print("Task 10: Training baseline model...")
        
        # Prepare training data
        train_images = [self.images_data[i] for i in self.train_indices]
        train_labels = [self.labels_data[i] for i in self.train_indices]
        
        # Load and preprocess training images (subset for speed)
        sample_size = min(1000, len(train_images))  # Limit for computational efficiency
        sample_indices = np.random.choice(len(train_images), size=sample_size, replace=False)
        
        X_train = []
        y_train = []
        label_to_idx = {label: idx for idx, label in enumerate(self.class_names)}
        
        print(f"Processing {sample_size} training samples for baseline...")
        for i in tqdm(sample_indices):
            img = self.preprocess_image(train_images[i])
            if img is not None:
                # Flatten image for logistic regression
                X_train.append(img.flatten())
                y_train.append(label_to_idx[train_labels[i]])
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        # Train logistic regression baseline
        baseline_model = LogisticRegression(max_iter=1000, random_state=self.random_seed)
        baseline_model.fit(X_train, y_train)
        
        # Predict on test set
        X_test_flat = self.X_test.reshape(len(self.X_test), -1)
        y_baseline_pred = baseline_model.predict(X_test_flat)
        
        baseline_accuracy = accuracy_score(self.y_test, y_baseline_pred)
        
        self.baseline_predictions = y_baseline_pred
        self.report_data['baseline'] = {
            'model_type': 'Logistic Regression',
            'training_samples': len(X_train),
            'accuracy': f"{baseline_accuracy:.4f}"
        }
        
        print(f"Baseline accuracy: {baseline_accuracy:.4f}")
    
    def task_11_statistical_test(self):
        """Task 11: Statistical test comparing model to baseline."""
        print("Task 11: Running statistical test...")
        
        # Per-sample accuracy comparison
        main_correct = (self.y_test == self.y_pred).astype(int)
        baseline_correct = (self.y_test == self.baseline_predictions).astype(int)
        
        # Paired t-test
        t_stat, p_value = stats.ttest_rel(main_correct, baseline_correct)
        
        main_accuracy = accuracy_score(self.y_test, self.y_pred)
        baseline_accuracy = accuracy_score(self.y_test, self.baseline_predictions)
        
        observed_diff = main_accuracy - baseline_accuracy
        effect_size = observed_diff / np.std(main_correct - baseline_correct)
        
        self.report_data['statistical_test'] = {
            'test_type': 'Paired t-test',
            'p_value': f"{p_value:.6f}",
            'observed_difference': f"{observed_diff:.4f}",
            'effect_size': f"{effect_size:.4f}",
            'significant': p_value < 0.05
        }
        
        print(f"Statistical test p-value: {p_value:.6f}, difference: {observed_diff:.4f}")
    
    def task_12_calibration_uncertainty(self):
        """Task 12: Calibration and uncertainty analysis."""
        print("Task 12: Computing calibration and uncertainty metrics...")
        
        # Calibration plot
        y_prob_max = np.max(self.y_pred_proba, axis=1)
        y_true_binary = (self.y_test == self.y_pred).astype(int)
        
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true_binary, y_prob_max, n_bins=10
        )
        
        plt.figure(figsize=(8, 6))
        plt.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
        plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        plt.xlabel("Mean Predicted Probability")
        plt.ylabel("Fraction of Positives")
        plt.title("Calibration Plot")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Save calibration plot
        cal_buffer = BytesIO()
        plt.savefig(cal_buffer, format='png', dpi=150, bbox_inches='tight')
        cal_buffer.seek(0)
        cal_base64 = base64.b64encode(cal_buffer.getvalue()).decode()
        plt.close()
        
        # Brier score
        brier_score = brier_score_loss(y_true_binary, y_prob_max)
        
        # Expected Calibration Error (ECE)
        bin_boundaries = np.linspace(0, 1, 11)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_prob_max > bin_lower) & (y_prob_max <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = y_true_binary[in_bin].mean()
                avg_confidence_in_bin = y_prob_max[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        # Predictive entropy
        entropy = -np.sum(self.y_pred_proba * np.log(self.y_pred_proba + 1e-10), axis=1)
        mean_entropy = np.mean(entropy)
        
        self.report_data['calibration'] = {
            'calibration_plot': cal_base64,
            'brier_score': f"{brier_score:.4f}",
            'ece': f"{ece:.4f}",
            'mean_entropy': f"{mean_entropy:.4f}"
        }
        
        print(f"Calibration - Brier Score: {brier_score:.4f}, ECE: {ece:.4f}")
    
    def apply_corruption(self, image, corruption_type, severity=1):
        """Apply corruption to image."""
        if corruption_type == 'gaussian_noise':
            noise = np.random.normal(0, 0.1 * severity, image.shape)
            return np.clip(image + noise, 0, 1)
        
        elif corruption_type == 'gaussian_blur':
            sigma = severity * 0.5
            return gaussian_filter(image, sigma=sigma)
        
        elif corruption_type == 'jpeg_compression':
            # Simulate JPEG compression
            pil_img = Image.fromarray((image * 255).astype(np.uint8))
            quality = max(10, 95 - severity * 15)
            buffer = BytesIO()
            pil_img.save(buffer, format='JPEG', quality=quality)
            buffer.seek(0)
            compressed = Image.open(buffer)
            return np.array(compressed) / 255.0
        
        elif corruption_type == 'occlusion':
            corrupted = image.copy()
            h, w = image.shape[:2]
            box_size = min(h, w) // (6 - severity)
            x = np.random.randint(0, w - box_size)
            y = np.random.randint(0, h - box_size)
            corrupted[y:y+box_size, x:x+box_size] = 0
            return corrupted
        
        return image
    
    def task_13_robustness_tests(self):
        """Task 13: Test model robustness to corruptions."""
        print("Task 13: Testing robustness...")
        
        corruptions = ['gaussian_noise', 'gaussian_blur', 'jpeg_compression', 'occlusion']
        robustness_results = []
        
        for corruption in corruptions:
            print(f"Testing {corruption}...")
            
            # Apply corruption to subset of test images for speed
            subset_size = min(200, len(self.X_test))
            indices = np.random.choice(len(self.X_test), size=subset_size, replace=False)
            
            X_corrupted = []
            for idx in indices:
                img_corrupted = self.apply_corruption(self.X_test[idx], corruption, severity=2)
                X_corrupted.append(img_corrupted)
            
            X_corrupted = np.array(X_corrupted)
            y_subset = self.y_test[indices]
            
            # Predict on corrupted images
            y_pred_corrupted = np.argmax(self.model.predict(X_corrupted, verbose=0), axis=1)
            
            # Compute metrics
            corrupted_accuracy = accuracy_score(y_subset, y_pred_corrupted)
            clean_accuracy = accuracy_score(y_subset, self.y_pred[indices])
            
            robustness_results.append({
                'corruption': corruption,
                'accuracy': f"{corrupted_accuracy:.4f}",
                'clean_accuracy': f"{clean_accuracy:.4f}",
                'degradation': f"{(clean_accuracy - corrupted_accuracy):.4f}"
            })
        
        # Create robustness plot
        corruptions_names = [r['corruption'] for r in robustness_results]
        accuracies = [float(r['accuracy']) for r in robustness_results]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(corruptions_names, accuracies)
        plt.title('Model Robustness to Corruptions')
        plt.ylabel('Accuracy')
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        # Save robustness plot
        rob_buffer = BytesIO()
        plt.savefig(rob_buffer, format='png', dpi=150, bbox_inches='tight')
        rob_buffer.seek(0)
        rob_base64 = base64.b64encode(rob_buffer.getvalue()).decode()
        plt.close()
        
        self.report_data['robustness'] = {
            'results': robustness_results,
            'plot': rob_base64
        }
        
        print(f"Robustness testing completed for {len(corruptions)} corruption types")
    
    def task_14_explainability(self):
        """Task 14: Generate explainability analysis."""
        print("Task 14: Generating explainability analysis...")
        
        try:
            # Simple gradient-based attribution (simplified Grad-CAM approach)
            sample_indices = np.random.choice(len(self.X_test), size=min(5, len(self.X_test)), replace=False)
            
            explanations = []
            
            for idx in sample_indices:
                try:
                    img = self.X_test[idx:idx+1]
                    true_class = self.y_test[idx]
                    pred_class = self.y_pred[idx]
                    
                    # Convert numpy array to TensorFlow tensor with explicit dtype
                    img_tensor = tf.cast(tf.convert_to_tensor(img), tf.float32)
                    
                    # Get gradients with respect to input
                    with tf.GradientTape() as tape:
                        tape.watch(img_tensor)
                        predictions = self.model(img_tensor)
                        loss = predictions[0, pred_class]
                    
                    gradients = tape.gradient(loss, img_tensor)
                    
                    if gradients is not None:
                        gradients = tf.reduce_mean(tf.abs(gradients), axis=-1)
                        
                        # Normalize for visualization
                        grad_min = tf.reduce_min(gradients)
                        grad_max = tf.reduce_max(gradients)
                        
                        if grad_max > grad_min:
                            grad_norm = (gradients - grad_min) / (grad_max - grad_min)
                        else:
                            grad_norm = gradients
                        
                        # Convert back to numpy for visualization
                        grad_norm_np = grad_norm.numpy()
                        
                        # Create visualization
                        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                        
                        axes[0].imshow(img[0])
                        axes[0].set_title('Original')
                        axes[0].axis('off')
                        
                        axes[1].imshow(grad_norm_np[0], cmap='hot')
                        axes[1].set_title('Gradient Attribution')
                        axes[1].axis('off')
                        
                        # Overlay
                        axes[2].imshow(img[0])
                        axes[2].imshow(grad_norm_np[0], cmap='hot', alpha=0.4)
                        axes[2].set_title(f'Overlay\nTrue: {self.class_names[true_class]}\nPred: {self.class_names[pred_class]}')
                        axes[2].axis('off')
                        
                        plt.tight_layout()
                        
                        # Save explanation
                        exp_buffer = BytesIO()
                        plt.savefig(exp_buffer, format='png', dpi=150, bbox_inches='tight')
                        exp_buffer.seek(0)
                        exp_base64 = base64.b64encode(exp_buffer.getvalue()).decode()
                        plt.close()
                        
                        explanations.append({
                            'sample_id': int(idx),
                            'true_class': self.class_names[true_class],
                            'pred_class': self.class_names[pred_class],
                            'explanation_image': exp_base64
                        })
                    
                except Exception as e:
                    print(f"Error processing sample {idx}: {e}")
                    continue
            
            self.report_data['explainability'] = {
                'method': 'Gradient-based Attribution',
                'explanations': explanations,
                'note': 'Simplified gradient attribution method used. Ground-truth masks not available.'
            }
            
            print(f"Generated explanations for {len(explanations)} samples")
            
        except Exception as e:
            print(f"Error in explainability analysis: {e}")
            # Fallback: create a minimal explainability section
            self.report_data['explainability'] = {
                'method': 'Gradient-based Attribution (Failed)',
                'explanations': [],
                'note': f'Explainability analysis failed: {str(e)}'
            }

    
    def task_15_efficiency_metrics(self):
        """Task 15: Compute efficiency metrics."""
        print("Task 15: Computing efficiency metrics...")
        
        # Model file size
        model_size = os.path.getsize(self.model_path)
        
        # Parameter count
        param_count = self.model.count_params()
        
        # Inference time measurement
        sample_batch = self.X_test[:min(50, len(self.X_test))]
        
        # Warm up
        _ = self.model.predict(sample_batch[:1], verbose=0)
        
        # Time inference
        start_time = time.time()
        _ = self.model.predict(sample_batch, verbose=0)
        end_time = time.time()
        
        avg_inference_time = (end_time - start_time) / len(sample_batch)
        
        # Memory usage approximation
        process = psutil.Process()
        memory_info = process.memory_info()
        peak_memory_mb = memory_info.rss / 1024 / 1024
        
        efficiency_metrics = {
            'model_size_bytes': model_size,
            'model_size_mb': f"{model_size / 1024 / 1024:.2f}",
            'parameter_count': param_count,
            'avg_inference_time_ms': f"{avg_inference_time * 1000:.2f}",
            'peak_memory_mb': f"{peak_memory_mb:.2f}",
            'quantization_tested': 'No',
            'pruning_tested': 'No'
        }
        
        self.report_data['efficiency'] = efficiency_metrics
        
        print(f"Efficiency metrics: {model_size/1024/1024:.2f}MB, {avg_inference_time*1000:.2f}ms/image")
    
    def task_16_summary_notes(self):
        """Task 16: Create summary and notes."""
        print("Task 16: Creating summary...")
        
        # Extract key metrics
        accuracy = float(self.report_data['primary_metrics']['overall_accuracy'])
        baseline_acc = float(self.report_data['baseline']['accuracy'])
        p_value = float(self.report_data['statistical_test']['p_value'])
        is_significant = self.report_data['statistical_test']['significant']
        
        summary_text = f"""
        <h3>Model Evaluation Summary</h3>
        <p><strong>Overall Performance:</strong> The model achieved an accuracy of {accuracy:.4f} on the test set, 
        compared to the baseline logistic regression accuracy of {baseline_acc:.4f}.</p>
        
        <p><strong>Statistical Significance:</strong> The performance difference is 
        {'statistically significant' if is_significant else 'not statistically significant'} 
        (p-value: {p_value:.6f}).</p>
        
        <p><strong>Practical Interpretation:</strong> The model shows 
        {'superior' if accuracy > baseline_acc else 'comparable'} performance compared to the baseline. 
        The calibration analysis and robustness tests provide insights into model reliability under different conditions.</p>
        
        <p><strong>Key Findings:</strong></p>
        <ul>
        <li>Model accuracy: {accuracy:.4f}</li>
        <li>Baseline comparison: {'+' if accuracy > baseline_acc else ''}{(accuracy - baseline_acc):.4f} difference</li>
        <li>Bootstrap 95% CI: [{self.report_data['bootstrap_ci']['ci_lower']}, {self.report_data['bootstrap_ci']['ci_upper']}]</li>
        <li>Brier Score: {self.report_data['calibration']['brier_score']}</li>
        </ul>
        """
        
        self.report_data['summary'] = {
            'text': summary_text,
            'best_accuracy': f"{accuracy:.4f}",
            'significant_improvement': is_significant,
            'practical_notes': 'Model evaluation completed successfully with comprehensive metrics.'
        }
        
        print("Summary created")
    
    def task_17_write_report(self):
        """Task 17: Generate HTML report."""
        print("Task 17: Writing HTML report...")
        
        # HTML template
        html_template = """
<!DOCTYPE html>
<html>
<head>
    <title>Model Evaluation Report</title>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body { 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            background-color: #f8f9fa;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 40px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        
        h1 { 
            color: #2c3e50;
            text-align: center;
            margin-bottom: 30px;
            font-size: 2.5em;
            border-bottom: 3px solid #3498db;
            padding-bottom: 15px;
        }
        
        h2 { 
            color: #34495e;
            margin: 30px 0 20px 0;
            font-size: 1.8em;
            border-left: 5px solid #3498db;
            padding-left: 15px;
            background: linear-gradient(to right, #ecf0f1, transparent);
            padding: 10px 0 10px 15px;
        }
        
        h3 { 
            color: #FFFFFF;
            margin: 25px 0 15px 0;
            font-size: 1.3em;
        }
        
        h4 {
            color: #7f8c8d;
            margin: 20px 0 10px 0;
        }
        
        table { 
            border-collapse: collapse;
            width: 100%;
            margin: 20px 0;
            background: white;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        th, td { 
            border: 1px solid #e0e0e0;
            padding: 12px 15px;
            text-align: left;
        }
        
        th { 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.9em;
            letter-spacing: 0.5px;
        }
        
        tr:nth-child(even) { 
            background-color: #f8f9fa;
        }
        
        tr:hover {
            background-color: #e3f2fd;
            transition: background-color 0.3s ease;
        }
        
        /* Image styling - This is key for making plots smaller */
        img { 
            max-width: 100%;
            height: auto;
            margin: 15px 0;
            border-radius: 8px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.15);
            display: block;
        }
        
        /* Specific sizing for different types of plots */
        .confusion-matrix img {
            max-width: 60%;
            margin: 0 auto;
        }
        
        .roc-curves img {
            max-width: 70%;
            margin: 0 auto;
        }
        
        .calibration-plot img {
            max-width: 60%;
            margin: 0 auto;
        }
        
        .robustness-plot img {
            max-width: 70%;
            margin: 0 auto;
        }
        
        .explanation-sample img {
            max-width: 80%;
            margin: 10px auto;
        }
        
        .metric-value { 
            font-weight: bold;
            color: #e74c3c;
            background: #ffeaa7;
            padding: 2px 6px;
            border-radius: 4px;
        }
        
        .section { 
            margin: 40px 0;
            padding: 25px;
            background: white;
            border-radius: 10px;
            border: 1px solid #e0e0e0;
        }
        
        .highlight-box {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
        }
        
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }
        
        .stat-card {
            background: linear-gradient(135deg, #74b9ff 0%, #0984e3 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        
        .stat-card h4 {
            margin: 0 0 10px 0;
            color: white;
        }
        
        .stat-value {
            font-size: 2em;
            font-weight: bold;
        }
        
        pre {
            background: #2d3748;
            color: #e2e8f0;
            padding: 15px;
            border-radius: 8px;
            overflow-x: auto;
            font-family: 'Courier New', monospace;
        }
        
        footer {
            margin-top: 50px;
            padding-top: 30px;
            border-top: 2px solid #e0e0e0;
            text-align: center;
            color: #7f8c8d;
            background: linear-gradient(to right, #f8f9fa, #e9ecef);
            padding: 20px;
            border-radius: 8px;
        }
        
        .summary-content {
            background: #f8f9fa;
            padding: 25px;
            border-radius: 10px;
            border-left: 5px solid #3498db;
        }
        
        /* Responsive design */
        @media (max-width: 768px) {
            .container { padding: 20px; }
            h1 { font-size: 2em; }
            h2 { font-size: 1.5em; }
            .stats-grid { grid-template-columns: 1fr; }
            img { max-width: 100% !important; }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔬 Model Evaluation Report</h1>
        
        <div class="highlight-box">
            <h2>📊 Quick Summary</h2>
            <div class="stats-grid">
                <div class="stat-card">
                    <h4>Overall Accuracy</h4>
                    <div class="stat-value">{{ primary_metrics.overall_accuracy }}</div>
                </div>
                <div class="stat-card">
                    <h4>Total Classes</h4>
                    <div class="stat-value">{{ dataset_summary.num_classes }}</div>
                </div>
                <div class="stat-card">
                    <h4>Test Samples</h4>
                    <div class="stat-value">{{ data_split.test_size }}</div>
                </div>
                <div class="stat-card">
                    <h4>Model Parameters</h4>
                    <div class="stat-value">{{ "{:,}".format(model_info.total_params) }}</div>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2>🔧 Environment Snapshot</h2>
            <table>
                <tr><th>Component</th><th>Version</th></tr>
                <tr><td>Python</td><td>{{ environment.python_version.split()[0] }}</td></tr>
                <tr><td>TensorFlow</td><td>{{ environment.tensorflow_version }}</td></tr>
                <tr><td>Random Seed</td><td>{{ environment.random_seed }}</td></tr>
                <tr><td>Timestamp</td><td>{{ environment.timestamp }}</td></tr>
            </table>
        </div>
        
        <div class="section">
            <h2>📊 Dataset Summary</h2>
            <p><strong>Total Images:</strong> <span class="metric-value">{{ dataset_summary.total_images }}</span></p>
            <p><strong>Number of Classes:</strong> <span class="metric-value">{{ dataset_summary.num_classes }}</span></p>
            <table>
                <tr><th>Class</th><th>Count</th><th>Percentage</th></tr>
                {% for item in dataset_summary.class_counts %}
                <tr>
                    <td>{{ item.Class }}</td>
                    <td>{{ item.Count }}</td>
                    <td>{{ "%.1f"|format((item.Count / dataset_summary.total_images) * 100) }}%</td>
                </tr>
                {% endfor %}
            </table>
        </div>
        
        <div class="section">
            <h2>🤖 Model Information</h2>
            <div class="stats-grid">
                <div class="stat-card">
                    <h4>Status</h4>
                    <div style="font-size: 1.2em;">✅ {{ model_info.status }}</div>
                </div>
                <div class="stat-card">
                    <h4>Input Shape</h4>
                    <div style="font-size: 1.2em;">{{ model_info.input_shape }}</div>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2>⚙️ Preprocessing</h2>
            <table>
                <tr><th>Parameter</th><th>Value</th></tr>
                <tr><td>Target Size</td><td>{{ preprocessing.target_size }}</td></tr>
                <tr><td>Normalization</td><td>{{ preprocessing.normalization }}</td></tr>
                <tr><td>Color Mode</td><td>{{ preprocessing.color_mode }}</td></tr>
            </table>
        </div>
        
        <div class="section">
            <h2>📈 Primary Metrics</h2>
            <div class="summary-content">
                <h3>Overall Accuracy: <span class="metric-value">{{ primary_metrics.overall_accuracy }}</span></h3>
            </div>
            <table>
                <tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr>
                {% for metric in primary_metrics.metrics_table %}
                <tr>
                    <td><strong>{{ metric.Class }}</strong></td>
                    <td>{{ metric.Precision }}</td>
                    <td>{{ metric.Recall }}</td>
                    <td>{{ metric['F1-Score'] }}</td>
                    <td>{{ metric.Support }}</td>
                </tr>
                {% endfor %}
            </table>
            
            <h3>🎯 Confidence Interval</h3>
            <p><strong>{{ bootstrap_ci.metric }} 95% CI:</strong> 
               <span class="metric-value">[{{ bootstrap_ci.ci_lower }}, {{ bootstrap_ci.ci_upper }}]</span></p>
        </div>
        
        <div class="section">
            <h2>📊 Visualization Analysis</h2>
            
            <h3>🔥 Confusion Matrix</h3>
            <div class="confusion-matrix">
                <img src="data:image/png;base64,{{ confusion_matrix.image }}" alt="Confusion Matrix">
            </div>
            
            <h3>📈 ROC Curves</h3>
            <div class="roc-curves">
                <img src="data:image/png;base64,{{ roc_curves.image }}" alt="ROC Curves">
            </div>
            <p><strong>Macro AUC:</strong> <span class="metric-value">{{ roc_curves.macro_auc }}</span></p>
        </div>
        
        <div class="section">
            <h2>🏆 Baseline Comparison</h2>
            <div class="stats-grid">
                <div class="stat-card">
                    <h4>Main Model</h4>
                    <div class="stat-value">{{ primary_metrics.overall_accuracy }}</div>
                </div>
                <div class="stat-card">
                    <h4>{{ baseline.model_type }}</h4>
                    <div class="stat-value">{{ baseline.accuracy }}</div>
                </div>
            </div>
            
            <h3>📊 Statistical Test</h3>
            <table>
                <tr><th>Metric</th><th>Value</th></tr>
                <tr><td>Test Type</td><td>{{ statistical_test.test_type }}</td></tr>
                <tr><td>P-value</td><td><span class="metric-value">{{ statistical_test.p_value }}</span></td></tr>
                <tr><td>Difference</td><td>{{ statistical_test.observed_difference }}</td></tr>
                <tr><td>Significant</td><td>{{ "✅ Yes" if statistical_test.significant else "❌ No" }}</td></tr>
            </table>
        </div>
        
        <div class="section">
            <h2>🎯 Calibration & Uncertainty</h2>
            <div class="calibration-plot">
                <img src="data:image/png;base64,{{ calibration.calibration_plot }}" alt="Calibration Plot">
            </div>
            <table>
                <tr><th>Metric</th><th>Value</th></tr>
                <tr><td>Brier Score</td><td>{{ calibration.brier_score }}</td></tr>
                <tr><td>ECE</td><td>{{ calibration.ece }}</td></tr>
                <tr><td>Mean Entropy</td><td>{{ calibration.mean_entropy }}</td></tr>
            </table>
        </div>
        
        <div class="section">
            <h2>🛡️ Robustness Analysis</h2>
            <div class="robustness-plot">
                <img src="data:image/png;base64,{{ robustness.plot }}" alt="Robustness Analysis">
            </div>
            <table>
                <tr><th>Corruption</th><th>Accuracy</th><th>Clean Accuracy</th><th>Degradation</th></tr>
                {% for result in robustness.results %}
                <tr>
                    <td><strong>{{ result.corruption.replace('_', ' ').title() }}</strong></td>
                    <td>{{ result.accuracy }}</td>
                    <td>{{ result.clean_accuracy }}</td>
                    <td><span class="metric-value">{{ result.degradation }}</span></td>
                </tr>
                {% endfor %}
            </table>
        </div>
        
        <div class="section">
            <h2>🔍 Explainability Analysis</h2>
            <p><strong>Method:</strong> {{ explainability.method }}</p>
            <p><em>{{ explainability.note }}</em></p>
            {% for exp in explainability.explanations %}
            <div class="explanation-sample">
                <h4>Sample {{ exp.sample_id }} - True: {{ exp.true_class }}, Predicted: {{ exp.pred_class }}</h4>
                <img src="data:image/png;base64,{{ exp.explanation_image }}" alt="Explanation {{ exp.sample_id }}">
            </div>
            {% endfor %}
        </div>
        
        <div class="section">
            <h2>⚡ Efficiency Metrics</h2>
            <table>
                <tr><th>Metric</th><th>Value</th></tr>
                <tr><td>Model Size</td><td><span class="metric-value">{{ efficiency.model_size_mb }} MB</span></td></tr>
                <tr><td>Parameters</td><td>{{ "{:,}".format(efficiency.parameter_count) }}</td></tr>
                <tr><td>Inference Time</td><td><span class="metric-value">{{ efficiency.avg_inference_time_ms }} ms</span></td></tr>
                <tr><td>Peak Memory</td><td>{{ efficiency.peak_memory_mb }} MB</td></tr>
            </table>
        </div>
        
        <div class="section">
            <h2>📋 Executive Summary</h2>
            <div class="summary-content">
                {{ summary.text | safe }}
            </div>
        </div>
        
        <div class="section">
            <h2>🔄 Reproduction Guide</h2>
            <table>
                <tr><th>Parameter</th><th>Value</th></tr>
                <tr><td>Random Seed</td><td>{{ environment.random_seed }}</td></tr>
                <tr><td>Split Ratio</td><td>{{ data_split.split_ratio }}</td></tr>
                <tr><td>Split Seed</td><td>{{ data_split.split_seed }}</td></tr>
            </table>
            <h3>Commands:</h3>
            <pre>python Evaluate.py</pre>
        </div>
        
        <footer>
            <h3>📄 Report Generated</h3>
            <p><em>{{ environment.timestamp }}</em></p>
            <p>🎯 <strong>Comprehensive AI Model Evaluation Complete</strong></p>
        </footer>
    </div>
</body>
</html>

        """
        
        # Render template
        template = Template(html_template)
        html_content = template.render(**self.report_data)
        
        # Write report
        with open('report.html', 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print("HTML report written to 'report.html'")
    
    def run_evaluation(self):
        """Run the complete evaluation pipeline."""
        print("Starting Model Evaluation Pipeline")
        print("=" * 50)
        
        start_time = time.time()
        
        try:
            # Run all tasks in order
            self.task_1_environment_snapshot()
            self.task_2_data_list_and_counts()
            self.task_3_data_split()
            
            if not self.task_4_load_model():
                print("Model loading failed. Stopping evaluation.")
                return
            
            self.task_5_preprocessing()
            self.task_6_model_inference()
            self.task_7_primary_metrics()
            self.task_8_confusion_matrix_roc()
            self.task_9_bootstrap_confidence_intervals()
            self.task_10_baseline_comparison()
            self.task_11_statistical_test()
            self.task_12_calibration_uncertainty()
            self.task_13_robustness_tests()
            self.task_14_explainability()
            self.task_15_efficiency_metrics()
            self.task_16_summary_notes()
            self.task_17_write_report()
            
            end_time = time.time()
            total_time = end_time - start_time
            
            print("=" * 50)
            print(f"Evaluation completed successfully in {total_time:.2f} seconds")
            print("Report saved as 'report.html'")
            
        except Exception as e:
            print(f"Error during evaluation: {e}")
            import traceback
            traceback.print_exc()

def main():
    """Main function to run the evaluation."""
    evaluator = ModelEvaluator(
        dataset_path='dataset',
        model_path='model.h5',
        random_seed=42
    )
    evaluator.run_evaluation()

if __name__ == "__main__":
    main()
