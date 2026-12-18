"""
Drum Transcription 모델 평가 (v5.3 모델용)
Version: 6.3
작성일: 2025-11-12

기능:
- v5.3 (Aggressive Training) 모델 평가
- drum_transcription_model_v3.h5 사용
"""

import os
from pathlib import Path
import numpy as np
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# Focal Loss 정의 (모델 로드용)
# ============================================================================

def focal_loss(gamma=2.0, alpha=0.25):
    """Focal Loss - 모델 로드를 위해 동일하게 정의"""
    def focal_loss_fixed(y_true, y_pred):
        epsilon = K.epsilon()
        y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)
        
        pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        focal_weight = alpha * K.pow(1 - pt, gamma)
        
        bce = -y_true * K.log(y_pred) - (1 - y_true) * K.log(1 - y_pred)
        loss = focal_weight * bce
        
        return K.mean(loss)
    
    return focal_loss_fixed


class DrumTranscriptionEvaluator:
    """드럼 자동 채보 모델 평가기"""
    
    def __init__(self, model_path, processed_dir="./groove_v2/processed",
                 output_dir="./groove_v2/output/evaluation_v3"):
        self.model_path = Path(model_path)
        self.processed_dir = Path(processed_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 설정 로드
        config_path = self.processed_dir / "config.json"
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.target_classes = self.config['target_classes']
        self.num_classes = self.config['num_classes']
        
        # 모델 로드 (custom loss function 포함)
        print(f"모델 로딩 중: {self.model_path}")
        
        # Custom objects 정의
        custom_objects = {
            'focal_loss_fixed': focal_loss(gamma=2.0, alpha=0.25)
        }
        
        try:
            self.model = keras.models.load_model(
                str(self.model_path),
                custom_objects=custom_objects
            )
            print(f"✓ 모델 로드 완료 (Focal Loss)")
        except:
            # Focal Loss가 아닌 경우 일반 로드
            self.model = keras.models.load_model(str(self.model_path))
            print(f"✓ 모델 로드 완료")
    
    def load_test_data(self, max_samples=None):
        """테스트 데이터 로드"""
        print(f"\n{'='*70}")
        print("테스트 데이터 로딩")
        print(f"{'='*70}\n")
        
        test_dir = self.processed_dir / "test"
        test_files = list(test_dir.glob("*.npz"))
        
        if max_samples:
            test_files = test_files[:max_samples]
        
        print(f"테스트 파일 수: {len(test_files)}")
        
        X_test = []
        y_test = []
        
        print("데이터 로딩 중...")
        for file_path in tqdm(test_files):
            data = np.load(file_path)
            melspec = data['melspec']
            labels = data['labels']
            
            # 채널 차원 추가
            melspec = melspec[..., np.newaxis]
            
            X_test.append(melspec)
            y_test.append(labels)
        
        print(f"✓ 로딩 완료")
        
        return X_test, y_test, test_files
    
    def evaluate_on_test_set(self, X_test, y_test, batch_size=8, threshold=0.5):
        """테스트 셋 평가"""
        print(f"\n{'='*70}")
        print("테스트 셋 평가")
        print(f"{'='*70}\n")
        
        all_predictions = []
        all_labels = []
        
        print("예측 중...")
        for i in tqdm(range(len(X_test))):
            X = X_test[i]
            y = y_test[i]
            
            # 예측
            y_pred_prob = self.model.predict(X[np.newaxis, ...], verbose=0)
            y_pred = (y_pred_prob > threshold).astype(int)
            
            # 수집
            all_predictions.append(y_pred[0])
            all_labels.append(y)
        
        print(f"✓ 예측 완료: {len(X_test)}개 샘플")
        
        # Flatten
        y_true_flat = np.concatenate([y for y in all_labels], axis=0)
        y_pred_flat = np.concatenate([y for y in all_predictions], axis=0)
        
        # 전체 성능
        print(f"\n{'='*70}")
        print("성능 지표 계산")
        print('='*70)
        
        total_frames = len(y_true_flat)
        print(f"\n총 프레임 수: {total_frames:,}")
        print(f"임계값: {threshold}")
        
        # 전체 메트릭
        from sklearn.metrics import accuracy_score, precision_score, recall_score
        
        accuracy = accuracy_score(y_true_flat, y_pred_flat)
        precision = precision_score(y_true_flat, y_pred_flat, average='micro', zero_division=0)
        recall = recall_score(y_true_flat, y_pred_flat, average='micro', zero_division=0)
        f1 = f1_score(y_true_flat, y_pred_flat, average='micro', zero_division=0)
        
        print(f"\n[전체 성능]")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-score:  {f1:.4f}")
        
        # 클래스별 성능
        print(f"\n[클래스별 성능]")
        
        class_metrics = []
        
        print(f"{'클래스':<20} {'Precision':<12} {'Recall':<12} {'F1-score':<12} {'Support':<10}")
        print('-'*70)
        
        for i, class_name in enumerate(self.target_classes):
            y_true_class = y_true_flat[:, i]
            y_pred_class = y_pred_flat[:, i]
            
            support = y_true_class.sum()
            
            if support > 0:
                prec = precision_score(y_true_class, y_pred_class, zero_division=0)
                rec = recall_score(y_true_class, y_pred_class, zero_division=0)
                f1_class = f1_score(y_true_class, y_pred_class, zero_division=0)
            else:
                prec = rec = f1_class = 0.0
            
            class_metrics.append({
                'class': class_name,
                'precision': prec,
                'recall': rec,
                'f1': f1_class,
                'support': int(support)
            })
            
            print(f"{class_name:<20} {prec:<12.4f} {rec:<12.4f} {f1_class:<12.4f} {support:<10}")
        
        # 결과 저장
        self.class_metrics = class_metrics
        self.overall_metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'threshold': threshold,
            'total_frames': total_frames
        }
        
        self.y_true_flat = y_true_flat
        self.y_pred_flat = y_pred_flat
    
    def plot_confusion_matrices(self):
        """클래스별 Confusion Matrix 시각화"""
        print(f"\n{'='*70}")
        print("Confusion Matrix 생성")
        print('='*70)
        
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, class_name in enumerate(self.target_classes):
            y_true_class = self.y_true_flat[:, i]
            y_pred_class = self.y_pred_flat[:, i]
            
            cm = confusion_matrix(y_true_class, y_pred_class)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                       xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
            axes[i].set_title(f'{class_name}', fontsize=10, fontweight='bold')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        
        output_path = self.output_dir / "confusion_matrices_v3.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Confusion Matrix 저장: {output_path}")
    
    def plot_performance_summary(self):
        """성능 요약 시각화"""
        print("\n성능 요약 시각화...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. 클래스별 Recall
        recalls = [m['recall'] for m in self.class_metrics]
        classes = [m['class'] for m in self.class_metrics]
        
        axes[0, 0].barh(classes, recalls, color='skyblue')
        axes[0, 0].set_xlabel('Recall')
        axes[0, 0].set_title('Class-wise Recall')
        axes[0, 0].set_xlim(0, 1)
        for i, v in enumerate(recalls):
            axes[0, 0].text(v + 0.01, i, f'{v:.3f}', va='center')
        
        # 2. 클래스별 Precision
        precisions = [m['precision'] for m in self.class_metrics]
        
        axes[0, 1].barh(classes, precisions, color='lightcoral')
        axes[0, 1].set_xlabel('Precision')
        axes[0, 1].set_title('Class-wise Precision')
        axes[0, 1].set_xlim(0, 1)
        for i, v in enumerate(precisions):
            axes[0, 1].text(v + 0.01, i, f'{v:.3f}', va='center')
        
        # 3. 클래스별 F1-score
        f1s = [m['f1'] for m in self.class_metrics]
        
        axes[1, 0].barh(classes, f1s, color='lightgreen')
        axes[1, 0].set_xlabel('F1-score')
        axes[1, 0].set_title('Class-wise F1-score')
        axes[1, 0].set_xlim(0, 1)
        for i, v in enumerate(f1s):
            axes[1, 0].text(v + 0.01, i, f'{v:.3f}', va='center')
        
        # 4. 전체 성능 요약
        metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-score']
        metrics_values = [
            self.overall_metrics['accuracy'],
            self.overall_metrics['precision'],
            self.overall_metrics['recall'],
            self.overall_metrics['f1']
        ]
        
        bars = axes[1, 1].bar(metrics_names, metrics_values, 
                             color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_title('Overall Performance')
        axes[1, 1].set_ylim(0, 1)
        
        for bar in bars:
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                          f'{height:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        output_path = self.output_dir / "performance_summary_v3.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ 성능 요약 저장: {output_path}")
    
    def save_report(self):
        """평가 리포트 저장"""
        report_path = self.output_dir / "evaluation_report_v3.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("Drum Transcription Model Evaluation Report (v5.3)\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"모델: {self.model_path}\n")
            f.write(f"임계값: {self.overall_metrics['threshold']}\n")
            f.write(f"총 프레임 수: {self.overall_metrics['total_frames']:,}\n\n")
            
            f.write("="*70 + "\n")
            f.write("전체 성능\n")
            f.write("="*70 + "\n")
            f.write(f"Accuracy:  {self.overall_metrics['accuracy']:.4f}\n")
            f.write(f"Precision: {self.overall_metrics['precision']:.4f}\n")
            f.write(f"Recall:    {self.overall_metrics['recall']:.4f}\n")
            f.write(f"F1-score:  {self.overall_metrics['f1']:.4f}\n\n")
            
            f.write("="*70 + "\n")
            f.write("클래스별 성능\n")
            f.write("="*70 + "\n")
            f.write(f"{'클래스':<20} {'Precision':<12} {'Recall':<12} {'F1-score':<12} {'Support':<10}\n")
            f.write("-"*70 + "\n")
            
            for m in self.class_metrics:
                f.write(f"{m['class']:<20} {m['precision']:<12.4f} {m['recall']:<12.4f} "
                       f"{m['f1']:<12.4f} {m['support']:<10}\n")
        
        print(f"\n✓ 평가 리포트 저장: {report_path}")


def main():
    print("="*70)
    print("Drum Transcription Model Evaluation v6.3 (for v5.3 model)")
    print("="*70)
    
    # v5.3 모델 경로
    model_path = "./groove_v2/models/final/drum_transcription_model_v3.h5"
    
    if not Path(model_path).exists():
        print(f"\n✗ 모델 파일을 찾을 수 없습니다: {model_path}")
        print("먼저 5_3_train_aggressive.py를 실행하여 모델을 학습하세요.")
        return
    
    print(f"\n✓ v5.3 모델 발견: {model_path}")
    
    # 평가 시작
    evaluator = DrumTranscriptionEvaluator(model_path)
    X_test, y_test, test_files = evaluator.load_test_data(max_samples=100)  # 100개 샘플로 평가
    evaluator.evaluate_on_test_set(X_test, y_test, batch_size=8, threshold=0.5)
    evaluator.plot_confusion_matrices()
    evaluator.plot_performance_summary()
    evaluator.save_report()
    
    print(f"\n{'='*70}")
    print("✓ 평가 완료!")
    print('='*70)
    print(f"\n결과 확인: groove_v2/output/evaluation_v3/")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n✗ 오류 발생: {e}")
        import traceback
        traceback.print_exc()

