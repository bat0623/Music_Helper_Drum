"""
Drum Transcription 모델 학습
Version: 5.1
작성일: 2025-11-11

기능:
1. 전처리된 데이터 로딩
2. 데이터 제너레이터
3. 모델 학습
4. 체크포인트 저장
5. 학습 과정 시각화
"""

import os
from pathlib import Path
import numpy as np
import json
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# 모델 아키텍처 임포트
import sys
sys.path.append(str(Path(__file__).parent))
from importlib import import_module


class GrooveDataGenerator(keras.utils.Sequence):
    """Groove 데이터 제너레이터"""
    
    def __init__(self, data_dir, batch_size=8, shuffle=True, max_length=500):
        """
        데이터 제너레이터 초기화
        
        Args:
            data_dir: 전처리된 데이터 디렉토리
            batch_size: 배치 크기
            shuffle: 셔플 여부
            max_length: 최대 시퀀스 길이 (프레임 수)
        """
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_length = max_length
        
        # 파일 리스트
        self.files = list(self.data_dir.glob("*.npz"))
        self.indices = np.arange(len(self.files))
        
        if self.shuffle:
            np.random.shuffle(self.indices)
        
        print(f"  데이터 제너레이터 초기화: {len(self.files)}개 파일")
    
    def __len__(self):
        """배치 수"""
        return int(np.ceil(len(self.files) / self.batch_size))
    
    def __getitem__(self, idx):
        """배치 가져오기"""
        # 배치 인덱스
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_files = [self.files[i] for i in batch_indices]
        
        # 배치 로드
        X_batch = []
        y_batch = []
        
        for file_path in batch_files:
            data = np.load(file_path)
            melspec = data['melspec']  # (n_mels, time)
            labels = data['labels']    # (time, num_classes)
            
            # 길이 제한
            if melspec.shape[1] > self.max_length:
                melspec = melspec[:, :self.max_length]
                labels = labels[:self.max_length]
            
            # 패딩 (같은 길이로)
            pad_width = self.max_length - melspec.shape[1]
            if pad_width > 0:
                melspec = np.pad(melspec, ((0, 0), (0, pad_width)), mode='constant')
                labels = np.pad(labels, ((0, pad_width), (0, 0)), mode='constant')
            
            # 차원 추가 (채널)
            melspec = melspec[..., np.newaxis]  # (n_mels, time, 1)
            
            # Transpose: (n_mels, time, 1) → (time, n_mels, 1)
            # 아니면 그대로 사용 (모델 설계에 따라)
            # 여기서는 (n_mels, time, 1) 그대로 사용
            
            X_batch.append(melspec)
            y_batch.append(labels)
        
        X_batch = np.array(X_batch, dtype=np.float32)
        y_batch = np.array(y_batch, dtype=np.float32)
        
        return X_batch, y_batch
    
    def on_epoch_end(self):
        """에폭 종료 시 셔플"""
        if self.shuffle:
            np.random.shuffle(self.indices)


class DrumTranscriptionTrainer:
    """드럼 자동 채보 모델 학습기"""
    
    def __init__(self, processed_dir="./groove_v2/processed",
                 model_dir="./groove_v2/models"):
        """
        학습기 초기화
        
        Args:
            processed_dir: 전처리된 데이터 디렉토리
            model_dir: 모델 저장 디렉토리
        """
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
        """데이터 제너레이터 생성"""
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
    
    def build_model(self):
        """모델 구축"""
        print(f"\n{'='*70}")
        print("모델 구축")
        print(f"{'='*70}\n")
        
        # 4_1_model_architecture.py에서 모델 생성
        try:
            model_architecture = import_module('4_1_model_architecture')
            model_builder = model_architecture.DrumTranscriptionModel(
                config_path=str(self.processed_dir / "config.json")
            )
            
            # CRNN 모델 생성
            model = model_builder.build_crnn_model(
                input_shape=(128, None, 1),
                cnn_filters=[32, 64, 128],
                lstm_units=[128, 64],
                dropout_rate=0.3
            )
            
            # 컴파일
            model_builder.compile_model(model, learning_rate=0.001)
            
            self.model = model
            
            print(f"\n✓ 모델 생성 완료")
            
        except Exception as e:
            print(f"✗ 모델 생성 실패: {e}")
            print("직접 모델을 생성합니다...")
            self._build_model_directly()
    
    def _build_model_directly(self):
        """모델 직접 생성 (fallback)"""
        from tensorflow.keras import layers, models
        
        inputs = keras.Input(shape=(128, None, 1), name='melspectrogram')
        
        # CNN
        x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 1))(x)
        
        x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 1))(x)
        
        x = layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 1))(x)
        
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
        
        # 컴파일
        model.compile(
            optimizer=keras.optimizers.Adam(0.001),
            loss=keras.losses.BinaryCrossentropy(),
            metrics=[
                keras.metrics.BinaryAccuracy(name='accuracy'),
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')
            ]
        )
        
        self.model = model
    
    def get_callbacks(self):
        """콜백 설정"""
        callbacks = [
            # 모델 체크포인트 - 최고 성능 저장
            keras.callbacks.ModelCheckpoint(
                filepath=str(self.model_dir / "checkpoints" / "best_model.h5"),
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            
            # 조기 종료
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            
            # 학습률 감소
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            ),
            
            # CSV 로거
            keras.callbacks.CSVLogger(
                filename=str(self.model_dir / "training_log.csv"),
                append=True
            )
        ]
        
        return callbacks
    
    def train(self, epochs=50, batch_size=8, max_length=500):
        """모델 학습"""
        print(f"\n{'='*70}")
        print("모델 학습 시작")
        print(f"{'='*70}\n")
        
        # 데이터 제너레이터
        train_gen, val_gen = self.create_data_generators(batch_size, max_length)
        
        # 모델 생성
        if self.model is None:
            self.build_model()
        
        # 콜백
        callbacks = self.get_callbacks()
        
        # 학습
        print(f"\n학습 설정:")
        print(f"  - Epochs: {epochs}")
        print(f"  - Batch size: {batch_size}")
        print(f"  - Max length: {max_length} frames")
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
        """최종 모델 저장"""
        if self.model is None:
            print("✗ 저장할 모델이 없습니다.")
            return
        
        final_path = self.model_dir / "final" / "drum_transcription_model.h5"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.model.save(final_path)
        print(f"\n✓ 최종 모델 저장: {final_path}")
    
    def plot_training_history(self):
        """학습 과정 시각화"""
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
        
        # Accuracy
        axes[0, 1].plot(history['accuracy'], label='Train Accuracy', linewidth=2)
        axes[0, 1].plot(history['val_accuracy'], label='Val Accuracy', linewidth=2)
        axes[0, 1].set_title('Accuracy', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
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
        
        # Recall
        axes[1, 1].plot(history['recall'], label='Train Recall', linewidth=2)
        axes[1, 1].plot(history['val_recall'], label='Val Recall', linewidth=2)
        axes[1, 1].set_title('Recall', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)
        
        plt.suptitle('Training History', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # 저장
        save_path = self.model_dir / "training_history.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 학습 과정 시각화 저장: {save_path}")
        
        plt.show()


def main():
    """메인 실행 함수"""
    print("\n" + "="*70)
    print("Drum Transcription Model Training v5.1")
    print("="*70)
    
    try:
        # 학습기 초기화
        trainer = DrumTranscriptionTrainer(
            processed_dir="./groove_v2/processed",
            model_dir="./groove_v2/models"
        )
        
        # 학습 파라미터
        print("\n학습 파라미터를 입력하세요 (기본값: Enter):")
        epochs = int(input("Epochs (기본값=50): ") or "50")
        batch_size = int(input("Batch size (기본값=8): ") or "8")
        max_length = int(input("Max length (기본값=500): ") or "500")
        
        # 학습
        trainer.train(
            epochs=epochs,
            batch_size=batch_size,
            max_length=max_length
        )
        
        # 최종 모델 저장
        trainer.save_final_model()
        
        # 학습 과정 시각화
        trainer.plot_training_history()
        
        print("\n" + "="*70)
        print("✓ 학습 완료!")
        print("="*70)
        print("\n다음 단계: python 6_1_evaluation.py")
        
    except FileNotFoundError as e:
        print(f"\n✗ 파일을 찾을 수 없습니다: {e}")
        print("먼저 3_1_preprocessing.py를 실행하세요.")
    except Exception as e:
        print(f"\n✗ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

