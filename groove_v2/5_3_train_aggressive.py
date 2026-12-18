"""
Drum Transcription 모델 학습 (더 공격적인 설정)
Version: 5.3
작성일: 2025-11-12

개선 사항:
- Focal Loss gamma 2.0 → 3.0 (더 공격적)
- pos_weight 증가 (드럼에 더 집중)
- EarlyStopping patience 15 → 25 (더 길게)
- Learning rate 조정

변경 이력:
- [5.3] 더 공격적인 설정
- [5.2] Focal Loss 도입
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

import sys
sys.path.append(str(Path(__file__).parent))
from importlib import import_module


# ============================================================================
# Focal Loss (더 강력한 버전)
# ============================================================================

def focal_loss_aggressive(gamma=3.0, alpha=0.25):
    """
    더 공격적인 Focal Loss
    gamma 3.0으로 증가 → 어려운 샘플에 더욱 집중
    """
    def focal_loss_fixed(y_true, y_pred):
        epsilon = K.epsilon()
        y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)
        
        pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        focal_weight = alpha * K.pow(1 - pt, gamma)
        
        bce = -y_true * K.log(y_pred) - (1 - y_true) * K.log(1 - y_pred)
        loss = focal_weight * bce
        
        return K.mean(loss)
    
    return focal_loss_fixed


def weighted_binary_crossentropy_aggressive(pos_weight=20.0):
    """
    더 강력한 Weighted BCE
    pos_weight 10.0 → 20.0
    """
    def loss(y_true, y_pred):
        epsilon = K.epsilon()
        y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)
        
        loss = -(pos_weight * y_true * K.log(y_pred) + 
                (1 - y_true) * K.log(1 - y_pred))
        
        return K.mean(loss)
    
    return loss


# ============================================================================
# 데이터 제너레이터 (동일)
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
# 더 공격적인 학습기
# ============================================================================

class AggressiveDrumTranscriptionTrainer:
    """더 공격적인 드럼 자동 채보 모델 학습기"""
    
    def __init__(self, processed_dir="./groove_v2/processed",
                 model_dir="./groove_v2/models"):
        self.processed_dir = Path(processed_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        config_path = self.processed_dir / "config.json"
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        print(f"✓ 설정 로드:")
        print(f"  - Train: {self.config['train_size']} samples")
        print(f"  - Val: {self.config['val_size']} samples")
        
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
    
    def build_model(self, loss_type='focal_aggressive'):
        print(f"\n{'='*70}")
        print(f"모델 구축 (Loss: {loss_type} - 공격적)")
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
        if loss_type == 'focal_aggressive':
            loss = focal_loss_aggressive(gamma=3.0, alpha=0.25)
            print("✓ 공격적 Focal Loss 사용 (gamma=3.0)")
        elif loss_type == 'weighted_aggressive':
            loss = weighted_binary_crossentropy_aggressive(pos_weight=20.0)
            print("✓ 공격적 Weighted BCE 사용 (weight=20.0)")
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
                filepath=str(self.model_dir / "checkpoints" / "best_model_v3.h5"),
                monitor='val_recall',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            
            keras.callbacks.EarlyStopping(
                monitor='val_recall',
                patience=25,  # 15 → 25 (더 길게!)
                restore_best_weights=True,
                mode='max',
                verbose=1
            ),
            
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_recall',
                factor=0.5,
                patience=10,  # 7 → 10
                min_lr=1e-6,
                mode='max',
                verbose=1
            ),
            
            keras.callbacks.CSVLogger(
                filename=str(self.model_dir / "training_log_v3.csv"),
                append=True
            )
        ]
        
        return callbacks
    
    def train(self, epochs=80, batch_size=8, max_length=500, loss_type='focal_aggressive'):
        print(f"\n{'='*70}")
        print("공격적 모델 학습 시작")
        print(f"{'='*70}\n")
        
        train_gen, val_gen = self.create_data_generators(batch_size, max_length)
        
        if self.model is None:
            self.build_model(loss_type=loss_type)
        
        callbacks = self.get_callbacks()
        
        print(f"\n학습 설정:")
        print(f"  - Epochs: {epochs}")
        print(f"  - Batch size: {batch_size}")
        print(f"  - Max length: {max_length} frames")
        print(f"  - Loss type: {loss_type}")
        print(f"  - EarlyStopping patience: 25")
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
        
        final_path = self.model_dir / "final" / "drum_transcription_model_v3.h5"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.model.save(final_path)
        print(f"\n✓ 최종 모델 저장: {final_path}")
    
    def plot_training_history(self):
        if self.history is None:
            return
        
        history = self.history.history
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        axes[0, 0].plot(history['loss'], label='Train Loss', linewidth=2)
        axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
        axes[0, 0].set_title('Loss', fontsize=14, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        axes[0, 1].plot(history['recall'], label='Train Recall', linewidth=2)
        axes[0, 1].plot(history['val_recall'], label='Val Recall', linewidth=2)
        axes[0, 1].set_title('Recall (핵심!)', fontsize=14, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        axes[1, 0].plot(history['precision'], label='Train Precision', linewidth=2)
        axes[1, 0].plot(history['val_precision'], label='Val Precision', linewidth=2)
        axes[1, 0].set_title('Precision', fontsize=14, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
        
        axes[1, 1].plot(history['auc'], label='Train AUC', linewidth=2)
        axes[1, 1].plot(history['val_auc'], label='Val AUC', linewidth=2)
        axes[1, 1].set_title('AUC', fontsize=14, fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)
        
        plt.suptitle('Training History (v5.3 - Aggressive)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = self.model_dir / "training_history_v3.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 학습 과정 시각화 저장: {save_path}")
        
        plt.show()


def main():
    """메인 실행 함수"""
    print("\n" + "="*70)
    print("Aggressive Drum Transcription Training v5.3")
    print("="*70)
    
    try:
        trainer = AggressiveDrumTranscriptionTrainer(
            processed_dir="./groove_v2/processed",
            model_dir="./groove_v2/models"
        )
        
        print("\n학습 파라미터:")
        print("  Epochs: 80 (권장)")
        print("  Batch size: 8")
        print("  Max length: 500")
        print("  Loss: Aggressive Focal Loss (gamma=3.0)")
        
        confirm = input("\n계속하시겠습니까? (y/n): ")
        if confirm.lower() != 'y':
            print("취소되었습니다.")
            return
        
        # 학습
        trainer.train(
            epochs=80,
            batch_size=8,
            max_length=500,
            loss_type='focal_aggressive'
        )
        
        trainer.save_final_model()
        trainer.plot_training_history()
        
        print("\n" + "="*70)
        print("✓ 공격적 학습 완료!")
        print("="*70)
        
    except Exception as e:
        print(f"\n✗ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

