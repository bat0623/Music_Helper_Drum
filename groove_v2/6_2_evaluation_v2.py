"""
Drum Transcription 모델 평가 (v5.2 모델용)
Version: 6.2
작성일: 2025-11-12

기능:
- v5.2 (Focal Loss) 모델 평가
- best_model_v2.h5 사용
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
                 output_dir="./groove_v2/output/evaluation_v2"):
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
            
            melspec = melspec[..., np.newaxis]
            
            X_test.append(melspec)
            y_test.append(labels)
        
        print(f"✓ 로딩 완료")
        
        return X_test, y_test, test_files
    
    def evaluate_on_test_set(self, X_test, y_test, batch_size=8):
        """테스트 셋 평가"""
        print(f"\n{'='*70}")
        print("테스트 셋 평가")
        print(f"{'='*70}\n")
        
        all_predictions = []
        all_labels = []
        
        print("예측 중...")
        for i in tqdm(range(0, len(X_test), batch_size)):
            batch_X = X_test[i:i+batch_size]
            batch_y = y_test[i:i+batch_size]
            
            max_len = max([x.shape[1] for x in batch_X])
            
            batch_X_padded = []
            batch_y_padded = []
            
            for x, y in zip(batch_X, batch_y):
                pad_width = max_len - x.shape[1]
                if pad_width > 0:
                    x = np.pad(x, ((0, 0), (0, pad_width), (0, 0)), mode='constant')
                    y = np.pad(y, ((0, pad_width), (0, 0)), mode='constant')
                
                batch_X_padded.append(x)
                batch_y_padded.append(y)
            
            batch_X_padded = np.array(batch_X_padded, dtype=np.float32)
            batch_y_padded = np.array(batch_y_padded, dtype=np.float32)
            
            predictions = self.model.predict(batch_X_padded, verbose=0)
            
            for j, (pred, label) in enumerate(zip(predictions, batch_y_padded)):
                original_length = y_test[i+j].shape[0]
                pred = pred[:original_length]
                label = label[:original_length]
                
                all_predictions.append(pred)
                all_labels.append(label)
        
        print(f"✓ 예측 완료: {len(all_predictions)}개 샘플")
        
        return all_predictions, all_labels
    
    def compute_metrics(self, predictions, labels, threshold=0.5):
        """성능 지표 계산"""
        print(f"\n{'='*70}")
        print("성능 지표 계산")
        print(f"{'='*70}\n")
        
        all_preds = np.concatenate([pred for pred in predictions], axis=0)
        all_labels = np.concatenate([label for label in labels], axis=0)
        
        all_preds_binary = (all_preds >= threshold).astype(int)
        all_labels_binary = all_labels.astype(int)
        
        print(f"총 프레임 수: {all_preds_binary.shape[0]:,}")
        print(f"임계값: {threshold}")
        
        # 전체 성능
        print(f"\n[전체 성능]")
        
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        accuracy = accuracy_score(all_labels_binary.flatten(), all_preds_binary.flatten())
        precision = precision_score(all_labels_binary, all_preds_binary, average='macro', zero_division=0)
        recall = recall_score(all_labels_binary, all_preds_binary, average='macro', zero_division=0)
        f1 = f1_score(all_labels_binary, all_preds_binary, average='macro', zero_division=0)
        
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-score:  {f1:.4f}")
        
        # 클래스별 성능
        print(f"\n[클래스별 성능]")
        print(f"{'클래스':<20} {'Precision':<12} {'Recall':<12} {'F1-score':<12} {'Support'}")
        print("-" * 70)
        
        class_metrics = []
        
        for i, class_name in enumerate(self.target_classes):
            y_true = all_labels_binary[:, i]
            y_pred = all_preds_binary[:, i]
            
            support = y_true.sum()
            
            if support > 0:
                prec = precision_score(y_true, y_pred, zero_division=0)
                rec = recall_score(y_true, y_pred, zero_division=0)
                f1_class = f1_score(y_true, y_pred, zero_division=0)
            else:
                prec = rec = f1_class = 0.0
            
            class_metrics.append({
                'class': class_name,
                'precision': prec,
                'recall': rec,
                'f1': f1_class,
                'support': support
            })
            
            print(f"{class_name:<20} {prec:<12.4f} {rec:<12.4f} {f1_class:<12.4f} {int(support)}")
        
        return {
            'overall': {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1
            },
            'per_class': class_metrics,
            'predictions_binary': all_preds_binary,
            'labels_binary': all_labels_binary
        }
    
    def plot_confusion_matrices(self, metrics):
        """클래스별 Confusion Matrix 시각화"""
        print(f"\n{'='*70}")
        print("Confusion Matrix 생성")
        print(f"{'='*70}\n")
        
        preds = metrics['predictions_binary']
        labels = metrics['labels_binary']
        
        try:
            plt.rcParams['font.family'] = 'Malgun Gothic'
            plt.rcParams['axes.unicode_minus'] = False
        except:
            pass
        
        fig, axes = plt.subplots(3, 3, figsize=(18, 16))
        axes = axes.flatten()
        
        for i, class_name in enumerate(self.target_classes):
            y_true = labels[:, i]
            y_pred = preds[:, i]
            
            cm = confusion_matrix(y_true, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       ax=axes[i], cbar=False)
            axes[i].set_title(f'{class_name}', fontsize=12, fontweight='bold')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
            axes[i].set_xticklabels(['Negative', 'Positive'])
            axes[i].set_yticklabels(['Negative', 'Positive'])
        
        plt.suptitle('Confusion Matrices per Class (v5.2)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = self.output_dir / "confusion_matrices_v2.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Confusion Matrix 저장: {save_path}")
        
        plt.show()
    
    def plot_performance_summary(self, metrics):
        """성능 요약 시각화"""
        print(f"\n성능 요약 시각화...")
        
        per_class = metrics['per_class']
        
        classes = [m['class'] for m in per_class]
        precisions = [m['precision'] for m in per_class]
        recalls = [m['recall'] for m in per_class]
        f1s = [m['f1'] for m in per_class]
        
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        axes[0].barh(classes, precisions, color='skyblue')
        axes[0].set_xlabel('Precision', fontweight='bold')
        axes[0].set_title('Precision per Class (v5.2)', fontsize=14, fontweight='bold')
        axes[0].set_xlim(0, 1)
        axes[0].grid(axis='x', alpha=0.3)
        
        axes[1].barh(classes, recalls, color='lightgreen')
        axes[1].set_xlabel('Recall', fontweight='bold')
        axes[1].set_title('Recall per Class (v5.2)', fontsize=14, fontweight='bold')
        axes[1].set_xlim(0, 1)
        axes[1].grid(axis='x', alpha=0.3)
        
        axes[2].barh(classes, f1s, color='lightcoral')
        axes[2].set_xlabel('F1-score', fontweight='bold')
        axes[2].set_title('F1-score per Class (v5.2)', fontsize=14, fontweight='bold')
        axes[2].set_xlim(0, 1)
        axes[2].grid(axis='x', alpha=0.3)
        
        plt.suptitle('Performance Summary (v5.2)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = self.output_dir / "performance_summary_v2.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 성능 요약 저장: {save_path}")
        
        plt.show()
    
    def save_evaluation_report(self, metrics):
        """평가 리포트 저장"""
        report_path = self.output_dir / "evaluation_report_v2.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("Drum Transcription Model Evaluation Report (v5.2)\n")
            f.write("="*70 + "\n\n")
            
            f.write("[모델 정보]\n")
            f.write(f"  모델 경로: {self.model_path}\n\n")
            
            f.write("[전체 성능]\n")
            overall = metrics['overall']
            f.write(f"  Accuracy:  {overall['accuracy']:.4f}\n")
            f.write(f"  Precision: {overall['precision']:.4f}\n")
            f.write(f"  Recall:    {overall['recall']:.4f}\n")
            f.write(f"  F1-score:  {overall['f1']:.4f}\n\n")
            
            f.write("[클래스별 성능]\n")
            f.write(f"{'클래스':<20} {'Precision':<12} {'Recall':<12} {'F1-score':<12} {'Support'}\n")
            f.write("-" * 70 + "\n")
            
            for m in metrics['per_class']:
                f.write(f"{m['class']:<20} {m['precision']:<12.4f} "
                       f"{m['recall']:<12.4f} {m['f1']:<12.4f} {int(m['support'])}\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("평가 완료\n")
            f.write("="*70 + "\n")
        
        print(f"\n✓ 평가 리포트 저장: {report_path}")


def main():
    """메인 실행 함수"""
    print("\n" + "="*70)
    print("Drum Transcription Model Evaluation v6.2 (for v5.2 model)")
    print("="*70)
    
    try:
        model_dir = Path("./groove_v2/models")
        
        # v5.2 모델 찾기
        best_model_v2 = model_dir / "checkpoints" / "best_model_v2.h5"
        final_model_v2 = model_dir / "final" / "drum_transcription_model_v2.h5"
        
        if best_model_v2.exists():
            model_path = best_model_v2
            print(f"\n✓ v5.2 모델 발견: {model_path}")
        elif final_model_v2.exists():
            model_path = final_model_v2
            print(f"\n✓ v5.2 최종 모델 발견: {model_path}")
        else:
            print("\n✗ v5.2 모델을 찾을 수 없습니다!")
            print("먼저 5_2_train_model_improved.py를 실행하세요.")
            return
        
        # 평가기 초기화
        evaluator = DrumTranscriptionEvaluator(
            model_path=model_path,
            processed_dir="./groove_v2/processed",
            output_dir="./groove_v2/output/evaluation_v2"
        )
        
        # 테스트 데이터 로드
        X_test, y_test, test_files = evaluator.load_test_data(max_samples=100)
        
        # 평가
        predictions, labels = evaluator.evaluate_on_test_set(X_test, y_test)
        
        # 성능 지표 계산
        metrics = evaluator.compute_metrics(predictions, labels, threshold=0.5)
        
        # 시각화
        evaluator.plot_confusion_matrices(metrics)
        evaluator.plot_performance_summary(metrics)
        
        # 리포트 저장
        evaluator.save_evaluation_report(metrics)
        
        print("\n" + "="*70)
        print("✓ 평가 완료!")
        print("="*70)
        print("\n결과 확인: groove_v2/output/evaluation_v2/")
        
    except FileNotFoundError as e:
        print(f"\n✗ 파일을 찾을 수 없습니다: {e}")
    except Exception as e:
        print(f"\n✗ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

