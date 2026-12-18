"""
Drum Transcription 추론 및 악보 생성
Version: 7.1
작성일: 2025-11-11

기능:
1. 새로운 오디오 파일 → MIDI 변환
2. 드럼 악보 타임라인 생성
3. 시각화
4. MIDI 파일 저장
"""

import os
from pathlib import Path
import numpy as np
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
import matplotlib.pyplot as plt
import librosa
import warnings
warnings.filterwarnings('ignore')

# MIDI 저장
try:
    import pretty_midi
    MIDI_AVAILABLE = True
except ImportError:
    print("⚠ pretty_midi가 필요합니다: pip install pretty-midi")
    MIDI_AVAILABLE = False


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


class DrumTranscriptionInference:
    """드럼 자동 채보 추론기"""
    
    # MIDI 노트 매핑 (General MIDI Drum Map)
    CLASS_TO_MIDI_NOTE = {
        'bass_drum': 36,
        'snare_drum': 38,
        'hihat_closed': 42,
        'hihat_open': 46,
        'low_tom': 45,
        'mid_tom': 47,
        'high_tom': 48,
        'crash_cymbal': 49,
        'ride_cymbal': 51,
    }
    
    def __init__(self, model_path, config_path="./groove_v2/processed/config.json"):
        """
        추론기 초기화
        
        Args:
            model_path: 학습된 모델 경로
            config_path: 전처리 설정 파일 경로
        """
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        
        # 설정 로드
        with open(self.config_path, 'r') as f:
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
            print(f"✓ 모델 로드 완료 (Focal Loss 지원)")
        except:
            # Focal Loss가 아닌 경우 일반 로드
            self.model = keras.models.load_model(str(self.model_path))
            print(f"✓ 모델 로드 완료")
    
    def audio_to_melspectrogram(self, audio_path):
        """오디오 → 멜 스펙트로그램"""
        print(f"\n오디오 파일 로딩: {audio_path}")
        
        # 오디오 로드
        y, sr = librosa.load(audio_path, sr=self.config['sr'])
        duration = len(y) / sr
        
        print(f"  길이: {duration:.2f}초")
        print(f"  샘플레이트: {sr} Hz")
        
        # 멜 스펙트로그램
        melspec = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=self.config['n_mels'],
            n_fft=self.config['n_fft'],
            hop_length=self.config['hop_length']
        )
        
        melspec_db = librosa.power_to_db(melspec, ref=np.max)
        
        # 차원 추가
        melspec_db = melspec_db[..., np.newaxis]  # (n_mels, time, 1)
        melspec_db = melspec_db[np.newaxis, ...]  # (1, n_mels, time, 1)
        
        return melspec_db, duration
    
    def predict(self, audio_path, threshold=0.5):
        """
        드럼 자동 채보 예측
        
        Args:
            audio_path: 오디오 파일 경로
            threshold: 예측 임계값
            
        Returns:
            results: 드럼 이벤트 리스트
            duration: 음원 길이
        """
        print(f"\n{'='*70}")
        print("드럼 자동 채보 시작")
        print(f"{'='*70}\n")
        
        # 전처리
        melspec, duration = self.audio_to_melspectrogram(audio_path)
        
        # 예측
        print(f"\n예측 중...")
        predictions = self.model.predict(melspec, verbose=0)
        
        print(f"✓ 예측 완료")
        print(f"  출력 형상: {predictions.shape}")
        
        # 후처리: 프레임 → 이벤트
        results = self._postprocess_predictions(predictions[0], threshold, duration)
        
        print(f"\n✓ 총 {len(results)}개의 드럼 이벤트 감지")
        
        return results, duration
    
    def _postprocess_predictions(self, predictions, threshold, duration):
        """
        예측 후처리: 프레임 → 이벤트
        
        Args:
            predictions: (num_frames, num_classes)
            threshold: 임계값
            duration: 음원 길이
            
        Returns:
            events: 드럼 이벤트 리스트
        """
        frame_rate = self.config['frame_rate']
        events = []
        
        # 이진화
        predictions_binary = (predictions >= threshold).astype(int)
        
        # 클래스별로 onset 감지
        for class_idx, class_name in enumerate(self.target_classes):
            class_preds = predictions_binary[:, class_idx]
            
            # Onset detection: 0 → 1 전환 지점
            onsets = np.where(np.diff(class_preds) == 1)[0] + 1
            
            # 또는 단순히 1인 프레임 (NMS 적용 가능)
            active_frames = np.where(class_preds == 1)[0]
            
            # NMS (Non-Maximum Suppression): 가까운 프레임 병합
            if len(active_frames) > 0:
                onset_frames = [active_frames[0]]
                
                for frame in active_frames[1:]:
                    if frame - onset_frames[-1] > 5:  # 5 프레임 이상 떨어짐
                        onset_frames.append(frame)
                
                # 시간 변환
                for frame in onset_frames:
                    time = frame / frame_rate
                    confidence = float(predictions[frame, class_idx])
                    
                    events.append({
                        'time': time,
                        'class': class_name,
                        'confidence': confidence,
                        'midi_note': self.CLASS_TO_MIDI_NOTE[class_name]
                    })
        
        # 시간순 정렬
        events.sort(key=lambda x: x['time'])
        
        return events
    
    def print_timeline(self, results, duration):
        """타임라인 출력"""
        print(f"\n{'='*70}")
        print("드럼 악보 타임라인")
        print(f"{'='*70}\n")
        
        print(f"총 길이: {duration:.2f}초")
        print(f"감지된 이벤트: {len(results)}개\n")
        
        # 클래스별 통계
        class_counts = {}
        for event in results:
            class_name = event['class']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        print(f"[클래스별 분포]")
        for class_name in sorted(class_counts.keys()):
            count = class_counts[class_name]
            print(f"  {class_name:20s}: {count:4d}개")
        
        # 타임라인
        print(f"\n[타임라인]")
        print(f"{'시간(초)':<10} {'드럼 종류':<20} {'신뢰도':<10}")
        print("-" * 50)
        
        for event in results[:100]:  # 최대 100개만 출력
            time_str = f"{event['time']:6.3f}"
            class_str = event['class']
            conf_str = f"{event['confidence']*100:5.1f}%"
            
            print(f"{time_str:<10} {class_str:<20} {conf_str:<10}")
        
        if len(results) > 100:
            print(f"... ({len(results) - 100}개 더 있음)")
    
    def visualize_timeline(self, results, duration, audio_path, save_path=None):
        """타임라인 시각화"""
        print(f"\n시각화 생성 중...")
        
        # 한글 폰트 설정
        try:
            plt.rcParams['font.family'] = 'Malgun Gothic'
            plt.rcParams['axes.unicode_minus'] = False
        except:
            pass
        
        fig, ax = plt.subplots(figsize=(20, 10))
        
        # 클래스별 y축 위치
        class_y_positions = {cls: i for i, cls in enumerate(self.target_classes)}
        colors = plt.cm.Set3(np.linspace(0, 1, self.num_classes))
        class_colors = {cls: colors[i] for i, cls in enumerate(self.target_classes)}
        
        # 이벤트 그리기
        for event in results:
            class_name = event['class']
            time = event['time']
            confidence = event['confidence']
            
            y_pos = class_y_positions[class_name]
            color = class_colors[class_name]
            
            # 마커 크기: 신뢰도에 비례
            size = confidence * 500
            
            ax.scatter(time, y_pos, s=size, c=[color], 
                      alpha=0.7, edgecolors='black', linewidth=2)
        
        # 축 설정
        ax.set_xlim(0, duration)
        ax.set_ylim(-0.5, self.num_classes - 0.5)
        ax.set_xlabel('시간 (초)', fontsize=14, fontweight='bold')
        ax.set_ylabel('드럼 종류', fontsize=14, fontweight='bold')
        ax.set_title(f'드럼 악보: {Path(audio_path).name}', 
                    fontsize=16, fontweight='bold')
        
        # y축 레이블
        ax.set_yticks(range(self.num_classes))
        ax.set_yticklabels(self.target_classes, fontsize=11)
        
        # 그리드
        ax.grid(True, alpha=0.3, axis='x')
        ax.grid(True, alpha=0.2, axis='y')
        
        # 범례
        legend_elements = []
        for class_name in self.target_classes:
            legend_elements.append(
                plt.scatter([], [], s=200, c=[class_colors[class_name]], 
                          alpha=0.7, edgecolors='black', linewidth=2,
                          label=class_name)
            )
        
        ax.legend(handles=legend_elements, loc='upper right', 
                 bbox_to_anchor=(1.12, 1), fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 시각화 저장: {save_path}")
        
        plt.show()
    
    def export_to_midi(self, results, output_path, tempo=120):
        """MIDI 파일로 저장"""
        if not MIDI_AVAILABLE:
            print("\n⚠ MIDI 저장을 위해 pretty_midi가 필요합니다.")
            return False
        
        print(f"\nMIDI 파일 생성 중...")
        
        # PrettyMIDI 객체 생성
        pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
        
        # 드럼 트랙 생성
        drum_program = pretty_midi.instrument_name_to_program('Acoustic Grand Piano')
        drums = pretty_midi.Instrument(program=drum_program, is_drum=True, name='Drums')
        
        # 이벤트 → MIDI 노트
        for event in results:
            note = pretty_midi.Note(
                velocity=100,
                pitch=event['midi_note'],
                start=event['time'],
                end=event['time'] + 0.1  # 짧은 duration
            )
            drums.notes.append(note)
        
        pm.instruments.append(drums)
        
        # 저장
        pm.write(str(output_path))
        print(f"✓ MIDI 파일 저장: {output_path}")
        
        return True


def main():
    """메인 실행 함수"""
    print("\n" + "="*70)
    print("Drum Transcription Inference v7.1")
    print("="*70)
    
    try:
        # 모델 경로
        model_dir = Path("./groove_v2/models")
        best_model = model_dir / "checkpoints" / "best_model.h5"
        final_model = model_dir / "final" / "drum_transcription_model.h5"
        
        if best_model.exists():
            model_path = best_model
        elif final_model.exists():
            model_path = final_model
        else:
            print("\n✗ 모델을 찾을 수 없습니다.")
            return
        
        # 추론기 초기화
        inferencer = DrumTranscriptionInference(
            model_path=model_path,
            config_path="./groove_v2/processed/config.json"
        )
        
        # 테스트 오디오 파일 선택
        test_audio_dir = Path("./TestSound")
        
        if not test_audio_dir.exists():
            print(f"\n✗ TestSound 폴더가 없습니다: {test_audio_dir}")
            return
        
        # 지원하는 오디오 형식
        audio_extensions = ['*.wav', '*.mp3', '*.flac', '*.ogg', '*.m4a', '*.aac']
        audio_files = []
        
        for ext in audio_extensions:
            audio_files.extend(test_audio_dir.glob(ext))
        
        if len(audio_files) == 0:
            print(f"\n✗ TestSound 폴더에 오디오 파일이 없습니다.")
            print(f"지원 형식: WAV, MP3, FLAC, OGG, M4A, AAC")
            return
        
        print(f"\n발견된 오디오 파일:")
        for i, audio_file in enumerate(audio_files):
            print(f"  {i+1}. {audio_file.name}")
        
        choice = int(input(f"\n분석할 파일 번호 (1-{len(audio_files)}): ")) - 1
        audio_path = audio_files[choice]
        
        # 예측
        results, duration = inferencer.predict(audio_path, threshold=0.5)
        
        # 타임라인 출력
        inferencer.print_timeline(results, duration)
        
        # 시각화
        output_dir = Path("./groove_v2/output/inference")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        base_name = audio_path.stem
        viz_path = output_dir / f"{base_name}_transcription.png"
        
        inferencer.visualize_timeline(results, duration, audio_path, save_path=viz_path)
        
        # MIDI 저장
        if MIDI_AVAILABLE:
            midi_path = output_dir / f"{base_name}_transcription.mid"
            inferencer.export_to_midi(results, midi_path)
        
        print("\n" + "="*70)
        print("✓ 추론 완료!")
        print("="*70)
        
    except FileNotFoundError as e:
        print(f"\n✗ 파일을 찾을 수 없습니다: {e}")
    except Exception as e:
        print(f"\n✗ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

