"""
Drum Transcription 모델 학습 (클래스 밸런싱 + EarlyStopping 제거)
Version: 5.4
작성일: 2025-11-13

핵심 개선:
- ✅ EarlyStopping 제거 (끝까지 학습)
- ✅ Class Weight 극단 조정 (bass_drum 낮춤, tom/crash 높임)
- ✅ Epochs 200 (충분히 학습)
- ✅ Max Length 400 (더 긴 시퀀스)
- ✅ Learning Rate 0.003 (더 빠르게)
- ✅ Focal Loss gamma 3.0 (더 공격적)

변경 이력:
- [5.4] 클래스 밸런싱 + EarlyStopping 제거
- [5.3] 더 공격적인 설정
- [5.2] Focal Loss 도입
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


# ============================================================================
# Focal Loss (강력한 버전)
# ============================================================================

def focal_loss_strong(gamma=3.0, alpha=0.35):
    """
    강력한 Focal Loss
    gamma 3.0: 어려운 샘플에 집중
    alpha 0.35: positive class 가중치 증가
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


# ============================================================================
# 클래스 밸런싱 데이터 제너레이터
# ============================================================================

class BalancedGrooveDataGenerator(keras.utils.Sequence):
    """클래스 밸런싱을 고려한 데이터 제너레이터"""
    
    def __init__(self, data_dir, batch_size=8, shuffle=True, max_length=400,
                 target_classes=None, class_weights=None):
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_length = max_length
        self.target_classes = target_classes
        self.class_weights = class_weights
        
        self.files = list(self.data_dir.glob("*.npz"))
        
        # 클래스별 샘플 분석
        if class_weights is not None:
            print(f"\n  [클래스 가중치 적용]")
            for class_name, weight in class_weights.items():
                print(f"    {class_name:20s}: {weight:.2f}")
        
        self.indices = np.arange(len(self.files))
        
        if self.shuffle:
            np.random.shuffle(self.indices)
        
        print(f"  데이터 제너레이터 초기화: {len(self.files)}개 파일")
        print(f"  Max Length: {self.max_length}")
    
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
            
            # Max length 적용
            if melspec.shape[1] > self.max_length:
                melspec = melspec[:, :self.max_length]
                labels = labels[:self.max_length]
            
            # Padding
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
# 클래스 밸런싱 학습기
# ============================================================================

class BalancedDrumTranscriptionTrainer:
    """클래스 밸런싱 드럼 자동 채보 모델 학습기"""
    
    def __init__(self, processed_dir="./groove_v2/processed",
                 model_dir="./groove_v2/models"):
        self.processed_dir = Path(processed_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # 설정 로드
        config_path = self.processed_dir / "config.json"
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.target_classes = self.config['target_classes']
        self.num_classes = self.config['num_classes']
        
        print(f"타겟 클래스 ({self.num_classes}개): {self.target_classes}")
    
    def calculate_class_weights(self):
        """
        클래스 가중치 계산
        
        전략: bass_drum은 낮추고, 소수 클래스는 높임
        """
        print(f"\n{'='*70}")
        print("클래스 가중치 계산")
        print('='*70)
        
        # 수동 설정 (데이터 분석 기반)
        class_weights = {
            'bass_drum': 0.2,      # 대폭 낮춤! (너무 많음)
            'snare_drum': 2.0,     # 약간 높임
            'hihat_closed': 2.5,   # 높임
            'hihat_open': 8.0,     # 많이 높임 (적음)
            'low_tom': 12.0,       # 매우 높임 (매우 적음)
            'mid_tom': 15.0,       # 최대 (거의 없음)
            'high_tom': 12.0,      # 매우 높임
            'crash_cymbal': 10.0,  # 매우 높임
            'ride_cymbal': 3.0,    # 높임
        }
        
        print(f"\n[클래스 가중치]")
        for class_name in self.target_classes:
            weight = class_weights.get(class_name, 1.0)
            print(f"  {class_name:20s}: {weight:6.2f}x")
        
        # Keras format으로 변환
        class_weight_dict = {i: class_weights.get(class_name, 1.0) 
                            for i, class_name in enumerate(self.target_classes)}
        
        return class_weight_dict, class_weights
    
    def build_model(self, max_length=400):
        """CRNN 모델 구축"""
        print(f"\n{'='*70}")
        print("모델 구축")
        print('='*70)
        
        n_mels = self.config['n_mels']
        
        inputs = keras.Input(shape=(n_mels, max_length, 1), name='input')
        
        # CNN layers
        x = keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.MaxPooling2D((2, 2))(x)
        x = keras.layers.Dropout(0.2)(x)
        
        x = keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.MaxPooling2D((2, 2))(x)
        x = keras.layers.Dropout(0.2)(x)
        
        x = keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.MaxPooling2D((2, 2))(x)
        x = keras.layers.Dropout(0.3)(x)
        
        # Reshape for RNN
        x = keras.layers.Permute((2, 1, 3))(x)
        shape = K.int_shape(x)
        x = keras.layers.Reshape((shape[1], shape[2] * shape[3]))(x)
        
        # RNN layers
        x = keras.layers.Bidirectional(keras.layers.LSTM(128, return_sequences=True, dropout=0.3))(x)
        x = keras.layers.Bidirectional(keras.layers.LSTM(128, return_sequences=True, dropout=0.3))(x)
        
        # Output
        outputs = keras.layers.TimeDistributed(
            keras.layers.Dense(self.num_classes, activation='sigmoid')
        )(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='drum_transcription_model')
        
        print(f"\n모델 구조:")
        model.summary()
        
        return model
    
    def train(self, epochs=200, batch_size=8, max_length=400, 
              learning_rate=0.003, loss_type='focal'):
        """
        모델 학습
        
        Args:
            epochs: 에폭 수 (200, EarlyStopping 없음)
            batch_size: 배치 크기
            max_length: 최대 시퀀스 길이 (400)
            learning_rate: 학습률 (0.003)
            loss_type: 'focal' 또는 'bce'
        """
        print(f"\n{'='*70}")
        print("Drum Transcription 모델 학습 v5.4 (클래스 밸런싱)")
        print('='*70)
        
        print(f"\n[학습 설정]")
        print(f"  Epochs: {epochs} (EarlyStopping 없음! 끝까지 학습)")
        print(f"  Batch Size: {batch_size}")
        print(f"  Max Length: {max_length}")
        print(f"  Learning Rate: {learning_rate}")
        print(f"  Loss Function: {loss_type.upper()}")
        
        # 클래스 가중치 계산
        class_weight_dict, class_weights = self.calculate_class_weights()
        
        # 데이터 제너레이터
        print(f"\n{'='*70}")
        print("데이터 로더 생성")
        print('='*70)
        
        train_gen = BalancedGrooveDataGenerator(
            self.processed_dir / "train",
            batch_size=batch_size,
            shuffle=True,
            max_length=max_length,
            target_classes=self.target_classes,
            class_weights=class_weights
        )
        
        val_gen = BalancedGrooveDataGenerator(
            self.processed_dir / "val",
            batch_size=batch_size,
            shuffle=False,
            max_length=max_length,
            target_classes=self.target_classes,
            class_weights=class_weights
        )
        
        # 모델 구축
        model = self.build_model(max_length=max_length)
        
        # Loss function
        if loss_type == 'focal':
            loss_fn = focal_loss_strong(gamma=3.0, alpha=0.35)
            loss_name = 'focal_loss_fixed'
        else:
            loss_fn = 'binary_crossentropy'
            loss_name = 'binary_crossentropy'
        
        # Compile
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss=loss_fn,
            metrics=[
                keras.metrics.BinaryAccuracy(name='accuracy'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.Precision(name='precision'),
            ]
        )
        
        # Callbacks (EarlyStopping 제거!)
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                filepath=str(self.model_dir / "checkpoints" / "best_model_v4.h5"),
                monitor='val_recall',
                mode='max',
                save_best_only=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-6,
                verbose=1
            ),
            keras.callbacks.CSVLogger(
                str(self.model_dir / "training_log_v4.csv")
            )
        ]
        
        print(f"\n{'='*70}")
        print("학습 시작 (EarlyStopping 없음 - 끝까지 학습)")
        print('='*70)
        
        # 학습
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            callbacks=callbacks,
            class_weight=class_weight_dict,
            verbose=1
        )
        
        print(f"\n✓ 학습 완료!")
        
        # 최종 모델 저장
        final_model_path = self.model_dir / "final" / "drum_transcription_model_v4.h5"
        final_model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(final_model_path)
        print(f"\n✓ 최종 모델 저장: {final_model_path}")
        
        # 학습 과정 시각화
        self.plot_training_history(history)
        
        return model, history
    
    def plot_training_history(self, history):
        """학습 과정 시각화"""
        print(f"\n학습 과정 시각화 중...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(history.history['loss'], label='Train Loss')
        axes[0, 0].plot(history.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy
        axes[0, 1].plot(history.history['accuracy'], label='Train Acc')
        axes[0, 1].plot(history.history['val_accuracy'], label='Val Acc')
        axes[0, 1].set_title('Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Recall
        axes[1, 0].plot(history.history['recall'], label='Train Recall')
        axes[1, 0].plot(history.history['val_recall'], label='Val Recall')
        axes[1, 0].set_title('Recall (가장 중요!)')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Recall')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Precision
        axes[1, 1].plot(history.history['precision'], label='Train Precision')
        axes[1, 1].plot(history.history['val_precision'], label='Val Precision')
        axes[1, 1].set_title('Precision')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Precision')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        save_path = self.model_dir / "training_history_v4.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ 학습 과정 시각화 저장: {save_path}")


def main():
    """메인 실행 함수"""
    print("\n" + "="*70)
    print("Drum Transcription Training v5.4 (클래스 밸런싱 + No EarlyStopping)")
    print("="*70)
    
    try:
        trainer = BalancedDrumTranscriptionTrainer(
            processed_dir="./groove_v2/processed",
            model_dir="./groove_v2/models"
        )
        
        # 사용자 입력
        print(f"\n[학습 설정]")
        
        epochs_input = input(f"Epochs (기본값=200, 권장): ").strip()
        epochs = int(epochs_input) if epochs_input else 200
        
        batch_size_input = input(f"Batch Size (기본값=8): ").strip()
        batch_size = int(batch_size_input) if batch_size_input else 8
        
        max_length_input = input(f"Max Length (기본값=400, 권장): ").strip()
        max_length = int(max_length_input) if max_length_input else 400
        
        lr_input = input(f"Learning Rate (기본값=0.003, 권장): ").strip()
        learning_rate = float(lr_input) if lr_input else 0.003
        
        print(f"\nLoss Function 선택:")
        print(f"  1. Focal Loss (gamma=3.0, alpha=0.35) - 권장")
        print(f"  2. Binary Crossentropy")
        
        loss_choice = input(f"선택 (1-2, 기본값=1): ").strip() or "1"
        loss_type = 'focal' if loss_choice == '1' else 'bce'
        
        # 확인
        print(f"\n{'='*70}")
        print(f"최종 설정 확인")
        print(f"{'='*70}")
        print(f"  Epochs: {epochs} ⚠️ EarlyStopping 없음!")
        print(f"  Batch Size: {batch_size}")
        print(f"  Max Length: {max_length}")
        print(f"  Learning Rate: {learning_rate}")
        print(f"  Loss: {loss_type.upper()}")
        print(f"\n예상 시간: {epochs * 2}~{epochs * 3}분")
        
        confirm = input(f"\n학습을 시작하시겠습니까? (y/n): ").strip().lower()
        if confirm != 'y':
            print("학습이 취소되었습니다.")
            return
        
        # 학습 시작
        model, history = trainer.train(
            epochs=epochs,
            batch_size=batch_size,
            max_length=max_length,
            learning_rate=learning_rate,
            loss_type=loss_type
        )
        
        print(f"\n{'='*70}")
        print("✓ 모든 작업 완료!")
        print('='*70)
        
        print(f"\n[생성된 파일]")
        print(f"  Best 모델: groove_v2/models/checkpoints/best_model_v4.h5")
        print(f"  Final 모델: groove_v2/models/final/drum_transcription_model_v4.h5")
        print(f"  학습 로그: groove_v2/models/training_log_v4.csv")
        print(f"  시각화: groove_v2/models/training_history_v4.png")
        
        print(f"\n[다음 단계]")
        print(f"  평가: python groove_v2/6_4_evaluation_v4.py")
        print(f"  추론: python groove_v2/7_5_inference_bpm.py")
        
    except KeyboardInterrupt:
        print(f"\n\n✗ 사용자에 의해 중단되었습니다.")
    except Exception as e:
        print(f"\n✗ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

