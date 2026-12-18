"""
Groove MIDI Dataset 전처리 파이프라인
Version: 3.1
작성일: 2025-11-11

기능:
1. 오디오 → 멜 스펙트로그램 변환
2. MIDI → 타겟 레이블 변환 (프레임 단위)
3. Train/Val/Test 분할
4. 전처리된 데이터 저장
"""

import os
from pathlib import Path
import numpy as np
import pandas as pdpip
from tqdm import tqdm
import json
import warnings
warnings.filterwarnings('ignore')

# 오디오 처리
try:
    import librosa
    AUDIO_AVAILABLE = True
except ImportError:
    print("✗ librosa가 필요합니다: pip install librosa")
    AUDIO_AVAILABLE = False
    exit(1)

# MIDI 처리
try:
    import pretty_midi
    MIDI_AVAILABLE = True
except ImportError:
    print("✗ pretty_midi가 필요합니다: pip install pretty-midi")
    MIDI_AVAILABLE = False
    exit(1)


class GroovePreprocessor:
    """Groove MIDI Dataset 전처리기"""
    
    # 9가지 드럼 클래스
    TARGET_CLASSES = [
        'bass_drum',      # 0
        'snare_drum',     # 1
        'hihat_closed',   # 2
        'hihat_open',     # 3
        'low_tom',        # 4
        'mid_tom',        # 5
        'high_tom',       # 6
        'crash_cymbal',   # 7
        'ride_cymbal',    # 8
    ]
    
    # MIDI 노트 → 클래스 매핑
    NOTE_TO_CLASS = {
        # Bass Drum (Kick)
        36: 0, 35: 0,
        # Snare
        38: 1, 40: 1,
        # Closed Hi-Hat
        42: 2, 44: 2,
        # Open Hi-Hat
        46: 3,
        # Low Tom
        41: 4, 43: 4, 45: 4,
        # Mid Tom
        47: 5,
        # High Tom
        48: 6, 50: 6,
        # Crash Cymbal
        49: 7, 57: 7, 52: 7, 55: 7,
        # Ride Cymbal
        51: 8, 59: 8,
    }
    
    def __init__(self, data_dir="./groove_v2/data", 
                 output_dir="./groove_v2/processed"):
        """
        전처리기 초기화
        
        Args:
            data_dir: Groove 원본 데이터 경로
            output_dir: 전처리 결과 저장 경로
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 오디오 설정
        self.config = {
            "sr": 22050,           # 샘플레이트
            "n_mels": 128,         # Mel bins
            "n_fft": 2048,         # FFT 윈도우 크기
            "hop_length": 512,     # Hop 길이
            "frame_rate": None,    # 계산됨: sr / hop_length
        }
        self.config["frame_rate"] = self.config["sr"] / self.config["hop_length"]
        
        print(f"✓ 전처리 설정:")
        print(f"  - 샘플레이트: {self.config['sr']} Hz")
        print(f"  - Mel bins: {self.config['n_mels']}")
        print(f"  - 프레임레이트: {self.config['frame_rate']:.2f} fps")
        
        # Groove 폴더 찾기
        self.groove_dir = self._find_groove_folder()
        if not self.groove_dir:
            raise FileNotFoundError(f"Groove 폴더를 찾을 수 없습니다: {self.data_dir}")
        
        print(f"✓ Groove 데이터 경로: {self.groove_dir}")
    
    def _find_groove_folder(self):
        """Groove 폴더 찾기"""
        for item in self.data_dir.rglob("*"):
            if item.is_dir() and 'groove' in item.name.lower():
                return item
        return None
    
    def find_audio_midi_pairs(self):
        """오디오-MIDI 페어 찾기"""
        print("\n오디오-MIDI 페어 검색 중...")
        
        audio_files = list(self.groove_dir.rglob("*.wav"))
        midi_files = list(self.groove_dir.rglob("*.mid")) + \
                     list(self.groove_dir.rglob("*.midi"))
        
        # stem으로 매칭
        audio_dict = {f.stem: f for f in audio_files}
        midi_dict = {f.stem: f for f in midi_files}
        
        pairs = []
        for stem in audio_dict:
            if stem in midi_dict:
                pairs.append({
                    'stem': stem,
                    'audio_path': audio_dict[stem],
                    'midi_path': midi_dict[stem]
                })
        
        print(f"✓ 총 {len(pairs):,}개의 페어 발견")
        return pairs
    
    def audio_to_melspectrogram(self, audio_path):
        """
        오디오 → 멜 스펙트로그램 변환
        
        Args:
            audio_path: 오디오 파일 경로
            
        Returns:
            melspec_db: 멜 스펙트로그램 (dB 스케일)
        """
        # 오디오 로드
        y, sr = librosa.load(audio_path, sr=self.config["sr"])
        
        # 멜 스펙트로그램 계산
        melspec = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=self.config["n_mels"],
            n_fft=self.config["n_fft"],
            hop_length=self.config["hop_length"]
        )
        
        # dB 스케일로 변환
        melspec_db = librosa.power_to_db(melspec, ref=np.max)
        
        return melspec_db
    
    def midi_to_frame_labels(self, midi_path, num_frames):
        """
        MIDI → 프레임 단위 레이블 변환
        
        Args:
            midi_path: MIDI 파일 경로
            num_frames: 총 프레임 수 (오디오 길이에 맞춤)
            
        Returns:
            labels: (num_frames, 9) 다중 레이블 배열
        """
        # 레이블 초기화
        labels = np.zeros((num_frames, len(self.TARGET_CLASSES)), dtype=np.float32)
        
        # MIDI 로드
        midi_data = pretty_midi.PrettyMIDI(str(midi_path))
        
        # 드럼 트랙 찾기
        drum_instruments = [inst for inst in midi_data.instruments if inst.is_drum]
        
        for inst in drum_instruments:
            for note in inst.notes:
                # MIDI 노트 번호 → 클래스 인덱스
                class_idx = self.NOTE_TO_CLASS.get(note.pitch, None)
                
                if class_idx is None:
                    continue  # 매핑되지 않은 노트는 무시
                
                # 시간 → 프레임 인덱스
                start_frame = int(note.start * self.config["frame_rate"])
                end_frame = int(note.end * self.config["frame_rate"])
                
                # 프레임 범위 체크
                start_frame = max(0, start_frame)
                end_frame = min(num_frames, end_frame)
                
                # 레이블 설정 (onset만 표시하거나, 지속 시간 표시)
                # 여기서는 onset만 표시 (onset detection 방식)
                if start_frame < num_frames:
                    labels[start_frame, class_idx] = 1.0
        
        return labels
    
    def process_single_pair(self, audio_path, midi_path):
        """
        단일 오디오-MIDI 페어 전처리
        
        Args:
            audio_path: 오디오 파일 경로
            midi_path: MIDI 파일 경로
            
        Returns:
            feature: 멜 스펙트로그램
            label: 프레임 단위 레이블
        """
        try:
            # 1. 오디오 → 멜 스펙트로그램
            melspec = self.audio_to_melspectrogram(audio_path)
            num_frames = melspec.shape[1]
            
            # 2. MIDI → 프레임 레이블
            labels = self.midi_to_frame_labels(midi_path, num_frames)
            
            # 형상 확인
            assert melspec.shape[1] == labels.shape[0], \
                f"프레임 수 불일치: melspec={melspec.shape[1]}, labels={labels.shape[0]}"
            
            return melspec, labels
            
        except Exception as e:
            print(f"  ✗ 처리 실패: {e}")
            return None, None
    
    def preprocess_dataset(self, pairs, split_ratios=(0.7, 0.15, 0.15)):
        """
        전체 데이터셋 전처리 및 분할
        
        Args:
            pairs: 오디오-MIDI 페어 리스트
            split_ratios: (train, val, test) 분할 비율
            
        Returns:
            split_data: {'train': [...], 'val': [...], 'test': [...]}
        """
        print(f"\n{'='*70}")
        print("데이터셋 전처리 시작")
        print(f"{'='*70}\n")
        
        processed_data = []
        failed_count = 0
        
        for pair in tqdm(pairs, desc="전처리 진행"):
            melspec, labels = self.process_single_pair(
                pair['audio_path'],
                pair['midi_path']
            )
            
            if melspec is not None and labels is not None:
                processed_data.append({
                    'stem': pair['stem'],
                    'melspec': melspec,
                    'labels': labels
                })
            else:
                failed_count += 1
        
        print(f"\n✓ 전처리 완료: {len(processed_data):,}개")
        print(f"  - 실패: {failed_count}개")
        
        # Train/Val/Test 분할
        print(f"\n데이터 분할 중... {split_ratios}")
        
        # 무작위 섞기
        np.random.seed(42)
        indices = np.random.permutation(len(processed_data))
        
        train_ratio, val_ratio, test_ratio = split_ratios
        train_end = int(len(processed_data) * train_ratio)
        val_end = train_end + int(len(processed_data) * val_ratio)
        
        train_indices = indices[:train_end]
        val_indices = indices[train_end:val_end]
        test_indices = indices[val_end:]
        
        split_data = {
            'train': [processed_data[i] for i in train_indices],
            'val': [processed_data[i] for i in val_indices],
            'test': [processed_data[i] for i in test_indices]
        }
        
        print(f"  - Train: {len(split_data['train']):,}개")
        print(f"  - Val: {len(split_data['val']):,}개")
        print(f"  - Test: {len(split_data['test']):,}개")
        
        return split_data
    
    def save_processed_data(self, split_data):
        """전처리된 데이터 저장"""
        print(f"\n{'='*70}")
        print("전처리 데이터 저장 중...")
        print(f"{'='*70}\n")
        
        for split_name, data_list in split_data.items():
            split_dir = self.output_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"{split_name.upper()} 저장 중...")
            
            for item in tqdm(data_list, desc=f"  {split_name}"):
                stem = item['stem']
                
                # NumPy 압축 포맷으로 저장 (.npz)
                save_path = split_dir / f"{stem}.npz"
                np.savez_compressed(
                    save_path,
                    melspec=item['melspec'],
                    labels=item['labels']
                )
            
            print(f"  ✓ {split_name}: {len(data_list):,}개 파일 저장 → {split_dir}")
        
        # 설정 저장
        config_path = self.output_dir / "config.json"
        with open(config_path, 'w') as f:
            config_to_save = {
                **self.config,
                'target_classes': self.TARGET_CLASSES,
                'num_classes': len(self.TARGET_CLASSES),
                'train_size': len(split_data['train']),
                'val_size': len(split_data['val']),
                'test_size': len(split_data['test'])
            }
            json.dump(config_to_save, f, indent=2)
        
        print(f"\n✓ 설정 저장: {config_path}")
    
    def run_pipeline(self):
        """전체 전처리 파이프라인 실행"""
        print(f"\n{'='*70}")
        print("Groove Dataset 전처리 파이프라인")
        print(f"{'='*70}\n")
        
        # 1. 오디오-MIDI 페어 찾기
        pairs = self.find_audio_midi_pairs()
        
        if len(pairs) == 0:
            print("✗ 처리할 페어가 없습니다.")
            return False
        
        # 2. 전처리 및 분할
        split_data = self.preprocess_dataset(pairs)
        
        # 3. 저장
        self.save_processed_data(split_data)
        
        print(f"\n{'='*70}")
        print("✓ 전처리 파이프라인 완료!")
        print(f"{'='*70}")
        
        return True


def main():
    """메인 실행 함수"""
    print("\n" + "="*70)
    print("Groove MIDI Dataset Preprocessor v3.1")
    print("="*70)
    
    try:
        # 전처리기 초기화
        preprocessor = GroovePreprocessor(
            data_dir="./groove_v2/data",
            output_dir="./groove_v2/processed"
        )
        
        # 파이프라인 실행
        success = preprocessor.run_pipeline()
        
        if success:
            print("\n다음 단계: python 4_1_model_architecture.py")
        else:
            print("\n전처리에 실패했습니다.")
    
    except Exception as e:
        print(f"\n✗ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

