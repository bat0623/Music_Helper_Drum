"""
Drum Transcription 모델 학습 (개선 버전)
Version: 5.2
작성일: 2025-11-12

개선 사항:
1. Focal Loss 사용 - 클래스 불균형 해결
2. Class Weights 적용
3. 임계값 조정 기능
4. 평가 지표 개선

변경 이력:
- [5.2] 클래스 불균형 문제 해결을 위한 손실 함수 개선
- [5.1] 초기 버전
"""

import os
from pathlib import Path
import numpy as np
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# 모델 아키텍처 임포트
import sys
sys.path.append(str(Path(__file__).parent))
from importlib import import_module


# ============================================================================
# Focal Loss - 클래스 불균형 문제 해결
# ============================================================================

def focal_loss(gamma=2.0, alpha=0.25):
    """
    Focal Loss - 어려운 샘플에 집중
    
    Args:
        gamma: focusing parameter (기본값 2.0)
        alpha: class weight (기본값 0.25)
    
    Returns:
        loss function
    """
    def focal_loss_fixed(y_true, y_pred):
        # Clip predictions to prevent log(0)
        epsilon = K.epsilon()
        y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)
        
        # Calculate focal loss
        pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        focal_weight = alpha * K.pow(1 - pt, gamma)
        
        # Binary crossentropy
        bce = -y_true * K.log(y_pred) - (1 - y_true) * K.log(1 - y_pred)
        
        # Apply focal weight
        loss = focal_weight * bce
        
        return K.mean(loss)
    
    return focal_loss_fixed


def weighted_binary_crossentropy(pos_weight=10.0):
    """
    Weighted BCE - Positive 샘플에 더 큰 가중치
    
    Args:
        pos_weight: positive 샘플 가중치 (기본값 10.0)
    """
    def loss(y_true, y_pred):
        epsilon = K.epsilon()
        y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)
        
        # Weighted BCE
        loss = -(pos_weight * y_true * K.log(y_pred) + 
                (1 - y_true) * K.log(1 - y_pred))
        
        return K.mean(loss)
    
    return loss


# ============================================================================
# 데이터 제너레이터 (5_1과 동일)
# ============================================================================

class GrooveDataGenerator(keras.utils.Sequence):
    """Groove 데이터 제너레이터"""
    
    def __init__(self, data_dir, batch_size=8, shuffle=True, max_length=500):
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_length = max_length
        
        self.files = list(self.data_dir.glob("*.npz"))
        self.indices = np.arange(len(self.files))
        
        if self.shuffle:
            np.random.shuffle(self.indices)
        
        print(f"  데이터 제너레이터 초기화: {len(self.files)}개 파일")
    
    def __len__(self):
        return int(np.ceil(len(self.files) / self.batch_size))
    
    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_files = [self.files[i] for i in batch_indices]
        
        X_batch = []
        y_batch = []
        
        for file_path in batch_files:
            data = np.load(file_path)
            melspec = data['melspec']
            labels = data['labels']
            
            if melspec.shape[1] > self.max_length:
                melspec = melspec[:, :self.max_length]
                labels = labels[:self.max_length]
            
            pad_width = self.max_length - melspec.shape[1]
            if pad_width > 0:
                melspec = np.pad(melspec, ((0, 0), (0, pad_width)), mode='constant')
                labels = np.pad(labels, ((0, pad_width), (0, 0)), mode='constant')
            
            melspec = melspec[..., np.newaxis]
            
            X_batch.append(melspec)
            y_batch.append(labels)
        
        X_batch = np.array(X_batch, dtype=np.float32)
        y_batch = np.array(y_batch, dtype=np.float32)
        
        return X_batch, y_batch
    
    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


# ============================================================================
# 개선된 학습기
# ============================================================================

class ImprovedDrumTranscriptionTrainer:
    """개선된 드럼 자동 채보 모델 학습기"""
    
    def __init__(self, processed_dir="./groove_v2/processed",
                 model_dir="./groove_v2/models"):
        self.processed_dir = Path(processed_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # 설정 로드
        config_path = self.processed_dir / "config.json"
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        print(f"✓ 설정 로드:")
        print(f"  - Train: {self.config['train_size']} samples")
        print(f"  - Val: {self.config['val_size']} samples")
        print(f"  - Test: {self.config['test_size']} samples")
        
        self.model = None
        self.history = None
    
    def create_data_generators(self, batch_size=8, max_length=500):
        print(f"\n{'='*70}")
        print("데이터 제너레이터 생성")
        print(f"{'='*70}\n")
        
        train_gen = GrooveDataGenerator(
            data_dir=self.processed_dir / "train",
            batch_size=batch_size,
            shuffle=True,
            max_length=max_length
        )
        
        val_gen = GrooveDataGenerator(
            data_dir=self.processed_dir / "val",
            batch_size=batch_size,
            shuffle=False,
            max_length=max_length
        )
        
        return train_gen, val_gen
    
    def build_model(self, loss_type='focal'):
        """
        모델 구축
        
        Args:
            loss_type: 'focal', 'weighted', 'bce' 중 선택
        """
        print(f"\n{'='*70}")
        print(f"모델 구축 (Loss: {loss_type})")
        print(f"{'='*70}\n")
        
        from tensorflow.keras import layers, models
        
        inputs = keras.Input(shape=(128, None, 1), name='melspectrogram')
        
        # CNN
        x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 1))(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 1))(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 1))(x)
        x = layers.Dropout(0.3)(x)
        
        # Reshape
        shape = x.shape
        x = layers.Reshape((-1, shape[1] * shape[3]))(x)
        
        # BiLSTM
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.3))(x)
        x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.3))(x)
        
        # Output
        outputs = layers.TimeDistributed(
            layers.Dense(self.config['num_classes'], activation='sigmoid')
        )(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        
        # 손실 함수 선택
        if loss_type == 'focal':
            loss = focal_loss(gamma=2.0, alpha=0.25)
            print("✓ Focal Loss 사용 - 어려운 샘플에 집중")
        elif loss_type == 'weighted':
            loss = weighted_binary_crossentropy(pos_weight=10.0)
            print("✓ Weighted BCE 사용 - Positive 샘플 강조")
        else:
            loss = keras.losses.BinaryCrossentropy()
            print("✓ 기본 BCE 사용")
        
        # 컴파일
        model.compile(
            optimizer=keras.optimizers.Adam(0.001),
            loss=loss,
            metrics=[
                keras.metrics.BinaryAccuracy(name='accuracy'),
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.AUC(name='auc'),
            ]
        )
        
        self.model = model
        print(f"\n✓ 모델 생성 완료")
    
    def get_callbacks(self):
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                filepath=str(self.model_dir / "checkpoints" / "best_model_v2.h5"),
                monitor='val_recall',  # Recall 기준!
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            
            keras.callbacks.EarlyStopping(
                monitor='val_recall',
                patience=15,
                restore_best_weights=True,
                mode='max',
                verbose=1
            ),
            
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_recall',
                factor=0.5,
                patience=7,
                min_lr=1e-6,
                mode='max',
                verbose=1
            ),
            
            keras.callbacks.CSVLogger(
                filename=str(self.model_dir / "training_log_v2.csv"),
                append=True
            )
        ]
        
        return callbacks
    
    def train(self, epochs=50, batch_size=8, max_length=500, loss_type='focal'):
        print(f"\n{'='*70}")
        print("개선된 모델 학습 시작")
        print(f"{'='*70}\n")
        
        # 데이터 제너레이터
        train_gen, val_gen = self.create_data_generators(batch_size, max_length)
        
        # 모델 생성
        if self.model is None:
            self.build_model(loss_type=loss_type)
        
        # 콜백
        callbacks = self.get_callbacks()
        
        print(f"\n학습 설정:")
        print(f"  - Epochs: {epochs}")
        print(f"  - Batch size: {batch_size}")
        print(f"  - Max length: {max_length} frames")
        print(f"  - Loss type: {loss_type}")
        print(f"\n학습 시작...\n")
        
        self.history = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        print(f"\n✓ 학습 완료!")
    
    def save_final_model(self):
        if self.model is None:
            print("✗ 저장할 모델이 없습니다.")
            return
        
        final_path = self.model_dir / "final" / "drum_transcription_model_v2.h5"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.model.save(final_path)
        print(f"\n✓ 최종 모델 저장: {final_path}")
    
    def plot_training_history(self):
        if self.history is None:
            print("✗ 시각화할 학습 기록이 없습니다.")
            return
        
        print(f"\n{'='*70}")
        print("학습 과정 시각화")
        print(f"{'='*70}\n")
        
        history = self.history.history
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Loss
        axes[0, 0].plot(history['loss'], label='Train Loss', linewidth=2)
        axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
        axes[0, 0].set_title('Loss', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # Recall (중요!)
        axes[0, 1].plot(history['recall'], label='Train Recall', linewidth=2)
        axes[0, 1].plot(history['val_recall'], label='Val Recall', linewidth=2)
        axes[0, 1].set_title('Recall (핵심 지표!)', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Recall')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        # Precision
        axes[1, 0].plot(history['precision'], label='Train Precision', linewidth=2)
        axes[1, 0].plot(history['val_precision'], label='Val Precision', linewidth=2)
        axes[1, 0].set_title('Precision', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
        
        # AUC
        axes[1, 1].plot(history['auc'], label='Train AUC', linewidth=2)
        axes[1, 1].plot(history['val_auc'], label='Val AUC', linewidth=2)
        axes[1, 1].set_title('AUC', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('AUC')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)
        
        plt.suptitle('Training History (v5.2 - Improved)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = self.model_dir / "training_history_v2.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 학습 과정 시각화 저장: {save_path}")
        
        plt.show()


def main():
    """메인 실행 함수"""
    print("\n" + "="*70)
    print("Improved Drum Transcription Model Training v5.2")
    print("="*70)
    
    try:
        trainer = ImprovedDrumTranscriptionTrainer(
            processed_dir="./groove_v2/processed",
            model_dir="./groove_v2/models"
        )
        
        # 학습 파라미터
        print("\n학습 파라미터를 입력하세요 (기본값: Enter):")
        epochs = int(input("Epochs (기본값=50): ") or "50")
        batch_size = int(input("Batch size (기본값=8): ") or "8")
        max_length = int(input("Max length (기본값=500): ") or "500")
        
        print("\n손실 함수 선택:")
        print("1. Focal Loss (권장)")
        print("2. Weighted BCE")
        print("3. 기본 BCE")
        loss_choice = input("선택 (1/2/3, 기본값=1): ") or "1"
        
        loss_type_map = {'1': 'focal', '2': 'weighted', '3': 'bce'}
        loss_type = loss_type_map.get(loss_choice, 'focal')
        
        # 학습
        trainer.train(
            epochs=epochs,
            batch_size=batch_size,
            max_length=max_length,
            loss_type=loss_type
        )
        
        trainer.save_final_model()
        trainer.plot_training_history()
        
        print("\n" + "="*70)
        print("✓ 개선된 학습 완료!")
        print("="*70)
        print("\n다음 단계: python 6_2_evaluation_improved.py")
        
    except Exception as e:
        print(f"\n✗ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

