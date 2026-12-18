"""
Drum Transcription 추론 - BPM 기반 박자 양자화 (v7.5)
Version: 7.5
작성일: 2025-11-13

주요 기능:
- ✅ BPM 기반 박자 그리드 생성
- ✅ 감지된 이벤트를 박자에 맞춰 양자화 (Quantization)
- ✅ 같은 박자에 중복 이벤트 제거
- ✅ 박자 그리드 시각화
- ✅ 자동 BPM 감지 (librosa) 또는 수동 입력

개선 효과:
- 박자에 맞지 않는 이벤트 제거
- "0.023초 간격" 같은 비현실적 상황 방지
- 음악적으로 자연스러운 결과

변경 이력:
- [7.5] BPM 기반 박자 양자화 버전
- [7.4] 개선된 후처리 버전
- [7.3] v5.3 모델용 버전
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
from scipy.signal import find_peaks

# MIDI 저장
try:
    import pretty_midi
    MIDI_AVAILABLE = True
except ImportError:
    print("⚠ pretty_midi가 필요합니다: pip install pretty-midi")
    MIDI_AVAILABLE = False


# ============================================================================
# Focal Loss 정의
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
    """드럼 자동 채보 추론기 (BPM 기반 양자화)"""
    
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
    
    # 클래스별 최소 간격
    MIN_INTERVALS = {
        'bass_drum': 0.08,
        'snare_drum': 0.08,
        'hihat_closed': 0.06,
        'hihat_open': 0.15,
        'low_tom': 0.10,
        'mid_tom': 0.10,
        'high_tom': 0.10,
        'crash_cymbal': 0.30,
        'ride_cymbal': 0.08,
    }
    
    # 클래스별 차등 Threshold
    CLASS_THRESHOLDS = {
        'bass_drum': 0.4,
        'snare_drum': 0.35,
        'hihat_closed': 0.35,
        'hihat_open': 0.35,
        'low_tom': 0.35,
        'mid_tom': 0.35,
        'high_tom': 0.35,
        'crash_cymbal': 0.35,
        'ride_cymbal': 0.35,
    }
    
    def __init__(self, model_path, config_path="./groove_v2/processed/config.json"):
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        
        with open(self.config_path, 'r') as f:
            self.config = json.load(f)
        
        self.target_classes = self.config['target_classes']
        self.num_classes = self.config['num_classes']
        
        # 모델 로드
        print(f"모델 로딩 중: {self.model_path}")
        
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
        
        return melspec_db, duration, y, sr
    
    def detect_bpm(self, y, sr):
        """자동 BPM 감지"""
        print(f"\n[BPM 자동 감지]")
        
        try:
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
            bpm = float(tempo)
            print(f"  감지된 BPM: {bpm:.1f}")
            return bpm
        except:
            print(f"  ✗ BPM 감지 실패")
            return None
    
    def create_beat_grid(self, duration, bpm, subdivision=16):
        """
        박자 그리드 생성
        
        Args:
            duration: 오디오 길이 (초)
            bpm: Beats Per Minute
            subdivision: 세분화 (16 = 16분음표)
        """
        beat_duration = 60.0 / bpm  # 1박자 길이 (초)
        grid_interval = beat_duration / (subdivision / 4)  # 그리드 간격
        
        num_grids = int(duration / grid_interval) + 1
        grid = np.arange(num_grids) * grid_interval
        
        return grid, grid_interval
    
    def quantize_to_grid(self, time, grid):
        """시간을 가장 가까운 그리드에 스냅"""
        idx = np.argmin(np.abs(grid - time))
        return grid[idx]
    
    def predict(self, audio_path, bpm=None, auto_detect_bpm=True, quantize=True):
        """
        드럼 자동 채보 예측 (BPM 기반)
        
        Args:
            audio_path: 오디오 파일 경로
            bpm: BPM (None이면 자동 감지 시도)
            auto_detect_bpm: BPM 자동 감지 여부
            quantize: 박자에 맞춰 양자화 여부
        """
        print(f"\n{'='*70}")
        print("드럼 자동 채보 시작 (v7.5 - BPM 기반 양자화)")
        print(f"{'='*70}\n")
        
        # 전처리
        melspec, duration, y, sr = self.audio_to_melspectrogram(audio_path)
        
        # BPM 처리
        if quantize:
            if bpm is None and auto_detect_bpm:
                bpm = self.detect_bpm(y, sr)
                if bpm is None:
                    print(f"⚠ BPM 자동 감지 실패 - 기본값 120 BPM 사용")
                    bpm = 120.0
            elif bpm is None:
                print(f"⚠ BPM 미지정 - 기본값 120 BPM 사용")
                bpm = 120.0
            
            print(f"\n[박자 그리드 생성]")
            print(f"  BPM: {bpm:.1f}")
            grid, grid_interval = self.create_beat_grid(duration, bpm, subdivision=16)
            print(f"  그리드 간격: {grid_interval*1000:.1f}ms (16분음표)")
            print(f"  총 그리드 수: {len(grid)}개")
            
            self.bpm = bpm
            self.grid = grid
            self.grid_interval = grid_interval
        else:
            self.bpm = None
            self.grid = None
            self.grid_interval = None
        
        # 예측
        print(f"\n예측 중...")
        predictions = self.model.predict(melspec, verbose=0)
        
        print(f"✓ 예측 완료")
        print(f"  출력 형상: {predictions.shape}")
        
        # 예측값 통계
        print(f"\n[예측값 통계]")
        print(f"  최소값: {predictions.min():.4f}")
        print(f"  최대값: {predictions.max():.4f}")
        print(f"  평균값: {predictions.mean():.4f}")
        print(f"  중앙값: {np.median(predictions):.4f}")
        
        # 후처리
        results = self._postprocess_predictions_advanced(
            predictions[0], 
            duration,
            quantize=quantize
        )
        
        print(f"\n✓ 총 {len(results)}개의 드럼 이벤트 감지")
        
        return results, duration, predictions
    
    def _postprocess_predictions_advanced(self, predictions, duration, quantize=True):
        """개선된 후처리 (BPM 양자화 포함)"""
        frame_rate = self.config['frame_rate']
        events = []
        
        print(f"\n[개선된 후처리 적용]")
        print(f"  - Onset Detection")
        print(f"  - Delta Filtering")
        print(f"  - Peak Finding")
        print(f"  - Minimum Interval")
        print(f"  - 클래스별 차등 Threshold")
        if quantize:
            print(f"  - BPM 기반 양자화 ⭐")
        
        for class_idx, class_name in enumerate(self.target_classes):
            class_preds = predictions[:, class_idx]
            threshold = self.CLASS_THRESHOLDS.get(class_name, 0.5)
            
            # Delta 계산
            delta = np.diff(class_preds, prepend=0)
            
            # Peak Finding
            peaks, properties = find_peaks(
                class_preds,
                height=threshold,
                distance=int(self.MIN_INTERVALS[class_name] * frame_rate),
                prominence=0.02
            )
            
            # Delta 필터링
            valid_peaks = []
            for peak in peaks:
                if peak > 0 and peak < len(delta):
                    if delta[peak] > 0.01 or (peak > 1 and delta[peak-1] > 0.01):
                        valid_peaks.append(peak)
            
            # 이벤트 생성
            for frame in valid_peaks:
                time = frame / frame_rate
                confidence = float(class_preds[frame])
                
                # BPM 양자화
                if quantize and self.grid is not None:
                    time_quantized = self.quantize_to_grid(time, self.grid)
                else:
                    time_quantized = time
                
                events.append({
                    'time': time_quantized,
                    'time_original': time,
                    'class': class_name,
                    'confidence': confidence,
                    'midi_note': self.CLASS_TO_MIDI_NOTE[class_name]
                })
            
            if len(valid_peaks) > 0:
                print(f"  {class_name:20s}: {len(valid_peaks):3d}개 (threshold={threshold:.2f})")
        
        # 시간순 정렬
        events.sort(key=lambda x: x['time'])
        
        # 같은 시간대(그리드)에 중복 제거
        if quantize:
            events = self._remove_duplicates_on_same_grid(events)
            print(f"\n  중복 제거 후: {len(events)}개")
        
        return events
    
    def _remove_duplicates_on_same_grid(self, events):
        """같은 그리드에 중복된 이벤트 제거 (신뢰도 높은 것만 남김)"""
        if len(events) == 0:
            return events
        
        # 시간별로 그룹화
        time_groups = {}
        for event in events:
            time_key = round(event['time'], 3)  # 1ms 단위로 그룹화
            if time_key not in time_groups:
                time_groups[time_key] = []
            time_groups[time_key].append(event)
        
        # 각 그룹에서 가장 신뢰도 높은 것만 선택
        filtered_events = []
        for time_key, group in time_groups.items():
            # 같은 클래스 중복 제거 (신뢰도 높은 것만)
            class_best = {}
            for event in group:
                class_name = event['class']
                if class_name not in class_best or event['confidence'] > class_best[class_name]['confidence']:
                    class_best[class_name] = event
            
            filtered_events.extend(class_best.values())
        
        filtered_events.sort(key=lambda x: x['time'])
        return filtered_events
    
    def print_timeline(self, results, duration):
        """타임라인 출력"""
        print(f"\n{'='*70}")
        print("드럼 악보 타임라인 (BPM 양자화)")
        print(f"{'='*70}\n")
        
        print(f"총 길이: {duration:.2f}초")
        print(f"감지된 이벤트: {len(results)}개")
        if self.bpm:
            print(f"BPM: {self.bpm:.1f}\n")
        
        if len(results) == 0:
            print("⚠️ 감지된 드럼 이벤트가 없습니다!")
            return
        
        class_counts = {}
        for event in results:
            class_name = event['class']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        print(f"[클래스별 분포]")
        for class_name in sorted(class_counts.keys()):
            count = class_counts[class_name]
            avg_interval = duration / count if count > 0 else 0
            print(f"  {class_name:20s}: {count:4d}개 (평균 간격: {avg_interval:.3f}초)")
        
        print(f"\n[타임라인 (처음 100개)]")
        print(f"{'시간(초)':<10} {'드럼 종류':<20} {'신뢰도':<10} {'간격(초)':<10} {'보정':<10}")
        print("-" * 70)
        
        prev_time = 0
        for i, event in enumerate(results[:100]):
            time_str = f"{event['time']:6.3f}"
            class_str = event['class']
            conf_str = f"{event['confidence']*100:5.1f}%"
            interval_str = f"{event['time'] - prev_time:6.3f}" if i > 0 else "-"
            
            # 보정 정도
            if 'time_original' in event:
                correction = abs(event['time'] - event['time_original'])
                correction_str = f"{correction*1000:5.1f}ms" if correction > 0.001 else "-"
            else:
                correction_str = "-"
            
            print(f"{time_str:<10} {class_str:<20} {conf_str:<10} {interval_str:<10} {correction_str:<10}")
            prev_time = event['time']
        
        if len(results) > 100:
            print(f"... ({len(results) - 100}개 더 있음)")
    
    def visualize_timeline(self, results, duration, audio_path, predictions, save_path=None):
        """타임라인 시각화 (박자 그리드 포함)"""
        try:
            plt.rcParams['font.family'] = 'Malgun Gothic'
            plt.rcParams['axes.unicode_minus'] = False
        except:
            pass
        
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(3, 1, height_ratios=[1, 1.5, 2])
        
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])
        ax3 = fig.add_subplot(gs[2])
        
        # 1. 예측값 분포
        ax1.hist(predictions.flatten(), bins=100, color='skyblue', edgecolor='black', alpha=0.7)
        ax1.axvline(0.4, color='red', linestyle='--', linewidth=2, label='bass_drum: 0.4')
        ax1.axvline(0.35, color='green', linestyle='--', linewidth=2, label='Others: 0.35')
        ax1.set_title('예측값 분포 (v7.5 - BPM 양자화)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('예측값', fontsize=12)
        ax1.set_ylabel('프레임 수', fontsize=12)
        ax1.legend(fontsize=9)
        ax1.grid(alpha=0.3)
        
        stats_text = f"Min: {predictions.min():.3f} | Max: {predictions.max():.3f} | Mean: {predictions.mean():.3f}"
        if self.bpm:
            stats_text += f" | BPM: {self.bpm:.1f}"
        ax1.text(0.5, 0.95, stats_text, transform=ax1.transAxes, 
                fontsize=11, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # 2. 클래스별 예측값
        time_axis = np.arange(predictions.shape[0]) / self.config['frame_rate']
        colors_pred = plt.cm.tab10(np.linspace(0, 1, self.num_classes))
        
        for class_idx, class_name in enumerate(self.target_classes):
            ax2.plot(time_axis, predictions[:, class_idx], 
                    label=class_name, alpha=0.6, linewidth=1, color=colors_pred[class_idx])
        
        # 박자 그리드 표시
        if self.grid is not None:
            for i, grid_time in enumerate(self.grid):
                if i % 4 == 0:  # 4분음표마다 진한 선
                    ax2.axvline(grid_time, color='red', alpha=0.3, linewidth=1, linestyle='-')
                else:
                    ax2.axvline(grid_time, color='gray', alpha=0.1, linewidth=0.5, linestyle=':')
        
        ax2.set_xlabel('시간 (초)', fontsize=12)
        ax2.set_ylabel('예측값', fontsize=12)
        ax2.set_title('클래스별 예측값 + 박자 그리드', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=9, ncol=3, loc='upper right')
        ax2.grid(alpha=0.3)
        ax2.set_xlim(0, duration)
        
        # 3. 드럼 타임라인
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
                
                ax3.scatter(time, y_pos, s=size, c=[color], 
                          alpha=0.7, edgecolors='black', linewidth=2)
            
            # 박자 그리드 표시
            if self.grid is not None:
                for i, grid_time in enumerate(self.grid):
                    if i % 4 == 0:
                        ax3.axvline(grid_time, color='red', alpha=0.2, linewidth=1)
                    else:
                        ax3.axvline(grid_time, color='gray', alpha=0.05, linewidth=0.5, linestyle=':')
            
            ax3.set_xlim(0, duration)
            ax3.set_ylim(-0.5, self.num_classes - 0.5)
            ax3.set_xlabel('시간 (초)', fontsize=14, fontweight='bold')
            ax3.set_ylabel('드럼 종류', fontsize=14, fontweight='bold')
            
            title = f'드럼 악보: {Path(audio_path).name} (v7.5)'
            if self.bpm:
                title += f' | BPM: {self.bpm:.1f}'
            ax3.set_title(title, fontsize=16, fontweight='bold')
            
            ax3.set_yticks(range(self.num_classes))
            ax3.set_yticklabels(self.target_classes, fontsize=11)
            ax3.grid(True, alpha=0.3, axis='x')
            ax3.grid(True, alpha=0.2, axis='y')
        else:
            ax3.text(0.5, 0.5, '감지된 드럼 이벤트 없음',
                    ha='center', va='center', transform=ax3.transAxes,
                    fontsize=16, color='red', fontweight='bold')
            ax3.set_xlim(0, duration)
        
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
        
        # BPM이 있으면 사용
        if self.bpm:
            tempo = self.bpm
        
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
        print(f"✓ MIDI 파일 저장: {output_path} (BPM: {tempo:.1f})")
        
        return True


def main():
    """메인 실행 함수"""
    print("\n" + "="*70)
    print("Drum Transcription Inference v7.5 (BPM 기반 양자화)")
    print("="*70)
    
    try:
        # v5.3 모델 경로
        model_path = Path("./groove_v2/models/final/drum_transcription_model_v3.h5")
        
        if not model_path.exists():
            print(f"\n✗ v5.3 모델을 찾을 수 없습니다: {model_path}")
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
        
        # BPM 설정
        print(f"\nBPM 설정:")
        print(f"  1. 자동 감지 (librosa)")
        print(f"  2. 수동 입력")
        print(f"  3. 양자화 사용 안 함 (BPM 없이)")
        
        bpm_choice = input(f"선택 (1-3, 기본값=1): ").strip() or "1"
        
        if bpm_choice == "1":
            bpm = None
            auto_detect = True
            quantize = True
        elif bpm_choice == "2":
            bpm = float(input(f"BPM 입력 (예: 120): "))
            auto_detect = False
            quantize = True
        else:
            bpm = None
            auto_detect = False
            quantize = False
        
        # 예측
        results, duration, predictions = inferencer.predict(
            audio_path,
            bpm=bpm,
            auto_detect_bpm=auto_detect,
            quantize=quantize
        )
        
        # 타임라인 출력
        inferencer.print_timeline(results, duration)
        
        # 시각화
        output_dir = Path("./groove_v2/output/inference")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        base_name = audio_path.stem
        viz_path = output_dir / f"{base_name}_transcription_v5.png"
        
        inferencer.visualize_timeline(results, duration, audio_path, predictions, save_path=viz_path)
        
        # MIDI 저장
        if MIDI_AVAILABLE and len(results) > 0:
            midi_path = output_dir / f"{base_name}_transcription_v5.mid"
            inferencer.export_to_midi(results, midi_path)
        
        print("\n" + "="*70)
        print("✓ 추론 완료!")
        print("="*70)
        
        print(f"\n[결과 파일]")
        print(f"  시각화: {viz_path}")
        if MIDI_AVAILABLE and len(results) > 0:
            print(f"  MIDI: {midi_path}")
        
        if quantize:
            print(f"\n[BPM 양자화 효과]")
            print(f"  ✅ 박자 그리드에 맞춰 이벤트 정렬")
            print(f"  ✅ 같은 박자에 중복 제거")
            print(f"  ✅ 음악적으로 자연스러운 결과")
            print(f"  ✅ 총 {len(results)}개 이벤트")
        
    except Exception as e:
        print(f"\n✗ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

