"""
Drum Transcription 모델 아키텍처
Version: 4.1
작성일: 2025-11-11

기능:
1. End-to-End Drum Transcription 모델 설계
2. CNN + BiLSTM 아키텍처
3. Multi-label 출력 (9 drums)
"""

import os
from pathlib import Path
import numpy as np
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import warnings
warnings.filterwarnings('ignore')


class DrumTranscriptionModel:
    """드럼 자동 채보 모델"""
    
    def __init__(self, config_path="./groove_v2/processed/config.json"):
        """
        모델 초기화
        
        Args:
            config_path: 전처리 설정 파일 경로
        """
        # 설정 로드
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.num_classes = self.config['num_classes']
        self.n_mels = self.config['n_mels']
        
        print(f"✓ 모델 설정 로드:")
        print(f"  - 멜 bins: {self.n_mels}")
        print(f"  - 클래스 수: {self.num_classes}")
        
        self.model = None
    
    def build_crnn_model(self, input_shape=(128, None, 1), 
                         cnn_filters=[32, 64, 128],
                         lstm_units=[128, 64],
                         dropout_rate=0.3):
        """
        CNN + BiLSTM 모델 구축
        
        Args:
            input_shape: (n_mels, time_steps, channels)
            cnn_filters: CNN 필터 수 리스트
            lstm_units: LSTM 유닛 수 리스트
            dropout_rate: Dropout 비율
            
        Returns:
            model: Keras 모델
        """
        print(f"\n{'='*70}")
        print("CRNN 모델 구축 중...")
        print(f"{'='*70}\n")
        
        # 입력 레이어
        inputs = keras.Input(shape=input_shape, name='melspectrogram')
        
        x = inputs
        
        # CNN 부분 - 특징 추출
        print("[CNN Layers]")
        for i, filters in enumerate(cnn_filters):
            x = layers.Conv2D(
                filters=filters,
                kernel_size=(3, 3),
                padding='same',
                activation='relu',
                name=f'conv2d_{i+1}'
            )(x)
            x = layers.BatchNormalization(name=f'bn_{i+1}')(x)
            x = layers.MaxPooling2D(
                pool_size=(2, 1),  # 주파수 축으로만 pooling
                name=f'maxpool_{i+1}'
            )(x)
            x = layers.Dropout(dropout_rate, name=f'dropout_{i+1}')(x)
            print(f"  Conv2D-{i+1}: {filters} filters")
        
        # CNN → RNN 변환
        # (batch, freq, time, channels) → (batch, time, features)
        print("\n[Reshape]")
        shape = x.shape
        x = layers.Reshape(
            target_shape=(-1, shape[1] * shape[3]),
            name='reshape'
        )(x)
        print(f"  Reshape: (batch, time, {shape[1] * shape[3]})")
        
        # BiLSTM 부분 - 시간적 패턴 학습
        print("\n[BiLSTM Layers]")
        for i, units in enumerate(lstm_units):
            return_sequences = i < len(lstm_units) - 1  # 마지막 레이어만 False
            x = layers.Bidirectional(
                layers.LSTM(
                    units=units,
                    return_sequences=True,  # 항상 시퀀스 반환
                    dropout=dropout_rate,
                    recurrent_dropout=dropout_rate,
                    name=f'lstm_{i+1}'
                ),
                name=f'bidirectional_{i+1}'
            )(x)
            print(f"  BiLSTM-{i+1}: {units} units")
        
        # 출력 레이어 - Multi-label classification
        print("\n[Output Layer]")
        outputs = layers.TimeDistributed(
            layers.Dense(self.num_classes, activation='sigmoid'),
            name='output'
        )(x)
        print(f"  Dense: {self.num_classes} classes (sigmoid)")
        
        # 모델 생성
        model = keras.Model(inputs=inputs, outputs=outputs, name='DrumTranscription')
        
        print(f"\n✓ 모델 생성 완료")
        
        return model
    
    def build_transformer_model(self, input_shape=(128, None, 1),
                                num_heads=8,
                                ff_dim=256,
                                num_transformer_blocks=4,
                                dropout_rate=0.3):
        """
        Transformer 기반 모델 구축 (실험용)
        
        Args:
            input_shape: (n_mels, time_steps, channels)
            num_heads: Multi-head attention 헤드 수
            ff_dim: Feed-forward 차원
            num_transformer_blocks: Transformer 블록 수
            dropout_rate: Dropout 비율
            
        Returns:
            model: Keras 모델
        """
        print(f"\n{'='*70}")
        print("Transformer 모델 구축 중...")
        print(f"{'='*70}\n")
        
        inputs = keras.Input(shape=input_shape, name='melspectrogram')
        
        # CNN feature extraction (초기)
        x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 1))(x)
        
        # Reshape for transformer
        shape = x.shape
        x = layers.Reshape((-1, shape[1] * shape[3]))(x)
        
        # Positional encoding (간단한 버전)
        # 실제로는 더 복잡한 positional encoding 필요
        
        # Transformer blocks
        for i in range(num_transformer_blocks):
            # Multi-head attention
            attn_output = layers.MultiHeadAttention(
                num_heads=num_heads,
                key_dim=shape[1] * shape[3] // num_heads,
                dropout=dropout_rate
            )(x, x)
            attn_output = layers.Dropout(dropout_rate)(attn_output)
            x = layers.LayerNormalization(epsilon=1e-6)(x + attn_output)
            
            # Feed-forward
            ff_output = layers.Dense(ff_dim, activation='relu')(x)
            ff_output = layers.Dropout(dropout_rate)(ff_output)
            ff_output = layers.Dense(shape[1] * shape[3])(ff_output)
            x = layers.LayerNormalization(epsilon=1e-6)(x + ff_output)
        
        # Output
        outputs = layers.TimeDistributed(
            layers.Dense(self.num_classes, activation='sigmoid')
        )(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='DrumTranscription_Transformer')
        
        print(f"\n✓ Transformer 모델 생성 완료")
        
        return model
    
    def compile_model(self, model, learning_rate=0.001):
        """
        모델 컴파일
        
        Args:
            model: Keras 모델
            learning_rate: 학습률
        """
        print(f"\n{'='*70}")
        print("모델 컴파일 중...")
        print(f"{'='*70}\n")
        
        # 옵티마이저
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        # 손실 함수 - Binary Crossentropy (multi-label)
        loss = keras.losses.BinaryCrossentropy()
        
        # 평가 지표
        metrics = [
            keras.metrics.BinaryAccuracy(name='accuracy'),
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
        ]
        
        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        print(f"✓ 컴파일 완료")
        print(f"  - Optimizer: Adam (lr={learning_rate})")
        print(f"  - Loss: BinaryCrossentropy")
        print(f"  - Metrics: {[m.name for m in metrics]}")
        
        self.model = model
    
    def print_model_summary(self, model):
        """모델 구조 요약"""
        print(f"\n{'='*70}")
        print("모델 구조 요약")
        print(f"{'='*70}\n")
        
        model.summary()
        
        # 파라미터 수 계산
        total_params = model.count_params()
        print(f"\n총 파라미터 수: {total_params:,}")
    
    def save_model_architecture(self, model, save_path="./groove_v2/models/architecture.json"):
        """모델 아키텍처 저장"""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # JSON으로 저장
        with open(save_path, 'w') as f:
            f.write(model.to_json())
        
        print(f"\n✓ 모델 아키텍처 저장: {save_path}")
    
    def test_model_io(self, model, batch_size=4, time_steps=100):
        """모델 입출력 테스트"""
        print(f"\n{'='*70}")
        print("모델 입출력 테스트")
        print(f"{'='*70}\n")
        
        # 더미 입력 생성
        dummy_input = np.random.randn(batch_size, self.n_mels, time_steps, 1).astype(np.float32)
        
        print(f"입력 형상: {dummy_input.shape}")
        
        # 예측
        output = model.predict(dummy_input, verbose=0)
        
        print(f"출력 형상: {output.shape}")
        print(f"출력 범위: [{output.min():.4f}, {output.max():.4f}]")
        
        # 출력 확인
        assert output.shape[0] == batch_size, "배치 크기 불일치"
        assert output.shape[2] == self.num_classes, "클래스 수 불일치"
        assert np.all((output >= 0) & (output <= 1)), "출력이 [0, 1] 범위를 벗어남"
        
        print(f"\n✓ 모델 입출력 테스트 통과")


def main():
    """메인 실행 함수"""
    print("\n" + "="*70)
    print("Drum Transcription Model Architecture v4.1")
    print("="*70)
    
    try:
        # 모델 빌더 초기화
        model_builder = DrumTranscriptionModel(
            config_path="./groove_v2/processed/config.json"
        )
        
        # 모델 선택
        print("\n모델 타입을 선택하세요:")
        print("1. CRNN (CNN + BiLSTM) - 권장")
        print("2. Transformer (실험용)")
        
        choice = input("\n선택 (1 또는 2, 기본값=1): ").strip() or "1"
        
        if choice == "1":
            # CRNN 모델
            model = model_builder.build_crnn_model(
                input_shape=(128, None, 1),
                cnn_filters=[32, 64, 128],
                lstm_units=[128, 64],
                dropout_rate=0.3
            )
        else:
            # Transformer 모델
            model = model_builder.build_transformer_model(
                input_shape=(128, None, 1),
                num_heads=8,
                ff_dim=256,
                num_transformer_blocks=4,
                dropout_rate=0.3
            )
        
        # 모델 컴파일
        model_builder.compile_model(model, learning_rate=0.001)
        
        # 모델 요약
        model_builder.print_model_summary(model)
        
        # 아키텍처 저장
        model_builder.save_model_architecture(model)
        
        # 입출력 테스트
        model_builder.test_model_io(model)
        
        print("\n" + "="*70)
        print("✓ 모델 아키텍처 설정 완료!")
        print("="*70)
        print("\n다음 단계: python 5_1_train_model.py")
        
    except FileNotFoundError as e:
        print(f"\n✗ 파일을 찾을 수 없습니다: {e}")
        print("먼저 3_1_preprocessing.py를 실행하세요.")
    except Exception as e:
        print(f"\n✗ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

