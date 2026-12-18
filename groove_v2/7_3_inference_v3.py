"""
Drum Transcription 추론 및 악보 생성 (v5.3 모델용)
Version: 7.3
작성일: 2025-11-13

개선 사항:
- v5.3 (Aggressive Training) 모델 사용
- Focal Loss로 학습된 모델에 최적화
- 다양한 임계값 테스트 기능 제공

변경 이력:
- [7.3] v5.3 모델용 버전
- [7.2] 낮은 임계값 버전 (v5.1 모델용)
- [7.1] 초기 버전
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
    """드럼 자동 채보 추론기 (v5.3)"""
    
    # MIDI 노트 매핑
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
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        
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
        
        y, sr = librosa.load(audio_path, sr=self.config['sr'])
        duration = len(y) / sr
        
        print(f"  길이: {duration:.2f}초")
        print(f"  샘플레이트: {sr} Hz")
        
        melspec = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=self.config['n_mels'],
            n_fft=self.config['n_fft'],
            hop_length=self.config['hop_length']
        )
        
        melspec_db = librosa.power_to_db(melspec, ref=np.max)
        melspec_db = melspec_db[..., np.newaxis]
        melspec_db = melspec_db[np.newaxis, ...]
        
        return melspec_db, duration
    
    def predict(self, audio_path, threshold=0.5):
        """
        드럼 자동 채보 예측 (v5.3 모델)
        
        Args:
            audio_path: 오디오 파일 경로
            threshold: 예측 임계값 (기본값 0.5)
        """
        print(f"\n{'='*70}")
        print("드럼 자동 채보 시작 (v5.3 모델)")
        print(f"{'='*70}\n")
        
        # 전처리
        melspec, duration = self.audio_to_melspectrogram(audio_path)
        
        # 예측
        print(f"\n예측 중... (임계값: {threshold})")
        predictions = self.model.predict(melspec, verbose=0)
        
        print(f"✓ 예측 완료")
        print(f"  출력 형상: {predictions.shape}")
        
        # 예측값 통계 출력
        print(f"\n[예측값 통계]")
        print(f"  최소값: {predictions.min():.4f}")
        print(f"  최대값: {predictions.max():.4f}")
        print(f"  평균값: {predictions.mean():.4f}")
        print(f"  중앙값: {np.median(predictions):.4f}")
        
        # 임계값 이상 프레임 비율
        above_threshold = (predictions >= threshold).sum()
        total_predictions = predictions.size
        percentage = above_threshold / total_predictions * 100
        print(f"  임계값({threshold}) 이상: {above_threshold}/{total_predictions} ({percentage:.2f}%)")
        
        # 후처리
        results = self._postprocess_predictions(predictions[0], threshold, duration)
        
        print(f"\n✓ 총 {len(results)}개의 드럼 이벤트 감지")
        
        return results, duration, predictions
    
    def _postprocess_predictions(self, predictions, threshold, duration):
        """예측 후처리"""
        frame_rate = self.config['frame_rate']
        events = []
        
        predictions_binary = (predictions >= threshold).astype(int)
        
        for class_idx, class_name in enumerate(self.target_classes):
            class_preds = predictions_binary[:, class_idx]
            active_frames = np.where(class_preds == 1)[0]
            
            if len(active_frames) > 0:
                onset_frames = [active_frames[0]]
                
                for frame in active_frames[1:]:
                    if frame - onset_frames[-1] > 5:
                        onset_frames.append(frame)
                
                for frame in onset_frames:
                    time = frame / frame_rate
                    confidence = float(predictions[frame, class_idx])
                    
                    events.append({
                        'time': time,
                        'class': class_name,
                        'confidence': confidence,
                        'midi_note': self.CLASS_TO_MIDI_NOTE[class_name]
                    })
        
        events.sort(key=lambda x: x['time'])
        
        return events
    
    def print_timeline(self, results, duration):
        """타임라인 출력"""
        print(f"\n{'='*70}")
        print("드럼 악보 타임라인")
        print(f"{'='*70}\n")
        
        print(f"총 길이: {duration:.2f}초")
        print(f"감지된 이벤트: {len(results)}개\n")
        
        if len(results) == 0:
            print("⚠️ 감지된 드럼 이벤트가 없습니다!")
            print("   임계값을 낮춰보세요 (예: 0.3 또는 0.4)")
            return
        
        class_counts = {}
        for event in results:
            class_name = event['class']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        print(f"[클래스별 분포]")
        for class_name in sorted(class_counts.keys()):
            count = class_counts[class_name]
            print(f"  {class_name:20s}: {count:4d}개")
        
        print(f"\n[타임라인 (처음 50개)]")
        print(f"{'시간(초)':<10} {'드럼 종류':<20} {'신뢰도':<10}")
        print("-" * 50)
        
        for event in results[:50]:
            time_str = f"{event['time']:6.3f}"
            class_str = event['class']
            conf_str = f"{event['confidence']*100:5.1f}%"
            
            print(f"{time_str:<10} {class_str:<20} {conf_str:<10}")
        
        if len(results) > 50:
            print(f"... ({len(results) - 50}개 더 있음)")
    
    def visualize_timeline(self, results, duration, audio_path, predictions, save_path=None):
        """타임라인 시각화 (예측값 분포 추가)"""
        try:
            plt.rcParams['font.family'] = 'Malgun Gothic'
            plt.rcParams['axes.unicode_minus'] = False
        except:
            pass
        
        # 2개 서브플롯: 예측값 분포 + 타임라인
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 14))
        
        # 1. 예측값 분포 히스토그램
        ax1.hist(predictions.flatten(), bins=100, color='skyblue', edgecolor='black', alpha=0.7)
        ax1.axvline(0.3, color='green', linestyle='--', linewidth=2, label='Threshold 0.3')
        ax1.axvline(0.5, color='orange', linestyle='--', linewidth=2, label='Threshold 0.5 (기본)')
        ax1.axvline(0.7, color='red', linestyle='--', linewidth=2, label='Threshold 0.7')
        ax1.set_title('예측값 분포 (전체 프레임) - v5.3 모델', fontsize=14, fontweight='bold')
        ax1.set_xlabel('예측값', fontsize=12)
        ax1.set_ylabel('프레임 수', fontsize=12)
        ax1.legend(fontsize=11)
        ax1.grid(alpha=0.3)
        
        # 통계 텍스트
        stats_text = f"Min: {predictions.min():.3f} | Max: {predictions.max():.3f} | Mean: {predictions.mean():.3f}"
        ax1.text(0.5, 0.95, stats_text, transform=ax1.transAxes, 
                fontsize=11, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # 2. 드럼 타임라인
        if len(results) > 0:
            class_y_positions = {cls: i for i, cls in enumerate(self.target_classes)}
            colors = plt.cm.Set3(np.linspace(0, 1, self.num_classes))
            class_colors = {cls: colors[i] for i, cls in enumerate(self.target_classes)}
            
            for event in results:
                class_name = event['class']
                time = event['time']
                confidence = event['confidence']
                
                y_pos = class_y_positions[class_name]
                color = class_colors[class_name]
                
                size = confidence * 500
                
                ax2.scatter(time, y_pos, s=size, c=[color], 
                          alpha=0.7, edgecolors='black', linewidth=2)
            
            ax2.set_xlim(0, duration)
            ax2.set_ylim(-0.5, self.num_classes - 0.5)
            ax2.set_xlabel('시간 (초)', fontsize=14, fontweight='bold')
            ax2.set_ylabel('드럼 종류', fontsize=14, fontweight='bold')
            ax2.set_title(f'드럼 악보: {Path(audio_path).name} (v5.3 모델)', 
                        fontsize=16, fontweight='bold')
            
            ax2.set_yticks(range(self.num_classes))
            ax2.set_yticklabels(self.target_classes, fontsize=11)
            
            ax2.grid(True, alpha=0.3, axis='x')
            ax2.grid(True, alpha=0.2, axis='y')
        else:
            ax2.text(0.5, 0.5, '감지된 드럼 이벤트 없음\n임계값을 낮춰보세요',
                    ha='center', va='center', transform=ax2.transAxes,
                    fontsize=16, color='red', fontweight='bold')
            ax2.set_xlim(0, duration)
        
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
        
        if len(results) == 0:
            print("\n⚠ 저장할 드럼 이벤트가 없습니다.")
            return False
        
        print(f"\nMIDI 파일 생성 중...")
        
        pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
        drum_program = pretty_midi.instrument_name_to_program('Acoustic Grand Piano')
        drums = pretty_midi.Instrument(program=drum_program, is_drum=True, name='Drums')
        
        for event in results:
            note = pretty_midi.Note(
                velocity=100,
                pitch=event['midi_note'],
                start=event['time'],
                end=event['time'] + 0.1
            )
            drums.notes.append(note)
        
        pm.instruments.append(drums)
        pm.write(str(output_path))
        print(f"✓ MIDI 파일 저장: {output_path}")
        
        return True


def main():
    """메인 실행 함수"""
    print("\n" + "="*70)
    print("Drum Transcription Inference v7.3 (v5.3 모델)")
    print("="*70)
    
    try:
        # v5.3 모델 경로
        model_path = Path("./groove_v2/models/final/drum_transcription_model_v3.h5")
        
        if not model_path.exists():
            print(f"\n✗ v5.3 모델을 찾을 수 없습니다: {model_path}")
            print("먼저 5_3_train_aggressive.py를 실행하여 모델을 학습하세요.")
            return
        
        print(f"\n✓ v5.3 모델 발견: {model_path}")
        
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
        
        audio_extensions = ['*.wav', '*.mp3', '*.flac', '*.ogg', '*.m4a', '*.aac']
        audio_files = []
        
        for ext in audio_extensions:
            audio_files.extend(test_audio_dir.glob(ext))
        
        if len(audio_files) == 0:
            print(f"\n✗ TestSound 폴더에 오디오 파일이 없습니다.")
            return
        
        print(f"\n발견된 오디오 파일:")
        for i, audio_file in enumerate(audio_files):
            print(f"  {i+1}. {audio_file.name}")
        
        choice = int(input(f"\n분석할 파일 번호 (1-{len(audio_files)}): ")) - 1
        audio_path = audio_files[choice]
        
        # 임계값 선택
        print(f"\n임계값 선택:")
        print(f"  1. 0.3 (낮음 - 민감하게 감지)")
        print(f"  2. 0.4 (보통)")
        print(f"  3. 0.5 (기본값 - 권장)")
        print(f"  4. 0.6 (높음)")
        print(f"  5. 0.7 (매우 높음 - 확실한 것만)")
        
        threshold_choice = input(f"선택 (1-5, 기본값=3): ").strip() or "3"
        threshold_map = {'1': 0.3, '2': 0.4, '3': 0.5, '4': 0.6, '5': 0.7}
        threshold = threshold_map.get(threshold_choice, 0.5)
        
        # 예측
        results, duration, predictions = inferencer.predict(audio_path, threshold=threshold)
        
        # 타임라인 출력
        inferencer.print_timeline(results, duration)
        
        # 시각화
        output_dir = Path("./groove_v2/output/inference")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        base_name = audio_path.stem
        viz_path = output_dir / f"{base_name}_transcription_v3.png"
        
        inferencer.visualize_timeline(results, duration, audio_path, predictions, save_path=viz_path)
        
        # MIDI 저장
        if MIDI_AVAILABLE and len(results) > 0:
            midi_path = output_dir / f"{base_name}_transcription_v3.mid"
            inferencer.export_to_midi(results, midi_path)
        
        print("\n" + "="*70)
        print("✓ 추론 완료!")
        print("="*70)
        
        print(f"\n[결과 파일]")
        print(f"  시각화: {viz_path}")
        if MIDI_AVAILABLE and len(results) > 0:
            print(f"  MIDI: {midi_path}")
        
    except Exception as e:
        print(f"\n✗ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

