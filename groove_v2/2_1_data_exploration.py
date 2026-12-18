"""
Groove MIDI Dataset 데이터 탐색 및 분석
Version: 2.1
작성일: 2025-11-11

기능:
1. 데이터셋 구조 상세 분석
2. 오디오-MIDI 페어 매칭 확인
3. 드럼 노트 분포 분석
4. 시각화 및 통계
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# MIDI 처리
try:
    import pretty_midi
    MIDI_AVAILABLE = True
except ImportError:
    print("⚠ pretty_midi가 설치되지 않았습니다. MIDI 분석 기능이 제한됩니다.")
    MIDI_AVAILABLE = False

# 오디오 처리
try:
    import librosa
    AUDIO_AVAILABLE = True
except ImportError:
    print("⚠ librosa가 설치되지 않았습니다. 오디오 분석 기능이 제한됩니다.")
    AUDIO_AVAILABLE = False


class GrooveDatasetExplorer:
    """Groove MIDI Dataset 탐색기"""
    
    # MIDI 드럼 노트 번호 매핑 (General MIDI Drum Map)
    DRUM_NOTE_MAP = {
        36: 'Kick (Bass Drum)',
        38: 'Snare',
        42: 'Closed Hi-Hat',
        46: 'Open Hi-Hat',
        41: 'Low Tom',
        47: 'Mid Tom',  # Low-Mid Tom
        48: 'High Tom',  # Hi-Mid Tom
        49: 'Crash Cymbal',
        51: 'Ride Cymbal',
        # 추가 매핑 (variation)
        35: 'Kick (Acoustic)',
        40: 'Snare (Electric)',
        43: 'Low Tom (Floor)',
        45: 'Low Tom',
        50: 'High Tom',
        57: 'Crash Cymbal 2',
        52: 'China Cymbal',
        55: 'Splash Cymbal',
        59: 'Ride Cymbal 2',
    }
    
    # 9가지 주요 드럼 클래스 (V1과 호환)
    TARGET_CLASSES = [
        'bass_drum',      # Kick
        'snare_drum',     # Snare
        'hihat_closed',   # Closed Hi-Hat
        'hihat_open',     # Open Hi-Hat
        'low_tom',        # Low Tom
        'mid_tom',        # Mid Tom
        'high_tom',       # High Tom
        'crash_cymbal',   # Crash
        'ride_cymbal',    # Ride
    ]
    
    def __init__(self, data_dir="./groove_v2/data"):
        """
        탐색기 초기화
        
        Args:
            data_dir: Groove 데이터가 있는 디렉토리
        """
        self.data_dir = Path(data_dir)
        self.groove_dir = self._find_groove_folder()
        
        if not self.groove_dir:
            raise FileNotFoundError(f"Groove 폴더를 찾을 수 없습니다: {self.data_dir}")
        
        print(f"✓ Groove 데이터 경로: {self.groove_dir}")
        
        # 파일 리스트
        self.audio_files = []
        self.midi_files = []
        self.csv_files = []
        
        self._scan_files()
    
    def _find_groove_folder(self):
        """Groove 폴더 찾기"""
        for item in self.data_dir.rglob("*"):
            if item.is_dir() and 'groove' in item.name.lower():
                return item
        return None
    
    def _scan_files(self):
        """파일 스캔"""
        print("\n파일 스캔 중...")
        
        self.audio_files = list(self.groove_dir.rglob("*.wav"))
        self.midi_files = list(self.groove_dir.rglob("*.mid")) + \
                          list(self.groove_dir.rglob("*.midi"))
        self.csv_files = list(self.groove_dir.rglob("*.csv"))
        
        print(f"  - 오디오 파일: {len(self.audio_files)}개")
        print(f"  - MIDI 파일: {len(self.midi_files)}개")
        print(f"  - CSV 파일: {len(self.csv_files)}개")
    
    def analyze_file_structure(self):
        """파일 구조 분석"""
        print(f"\n{'='*70}")
        print("파일 구조 분석")
        print(f"{'='*70}\n")
        
        # 오디오-MIDI 페어 확인
        audio_stems = {f.stem for f in self.audio_files}
        midi_stems = {f.stem for f in self.midi_files}
        
        matched_pairs = audio_stems & midi_stems
        audio_only = audio_stems - midi_stems
        midi_only = midi_stems - audio_stems
        
        print(f"[페어 매칭]")
        print(f"  - 매칭된 페어: {len(matched_pairs)}개")
        print(f"  - 오디오만 있음: {len(audio_only)}개")
        print(f"  - MIDI만 있음: {len(midi_only)}개")
        
        if len(matched_pairs) > 0:
            print(f"\n✓ 총 {len(matched_pairs)}개의 완전한 오디오-MIDI 페어 발견")
        else:
            print(f"\n⚠ 매칭된 페어가 없습니다. 파일 구조를 확인하세요.")
        
        return matched_pairs
    
    def analyze_metadata(self):
        """메타데이터 CSV 분석"""
        print(f"\n{'='*70}")
        print("메타데이터 분석")
        print(f"{'='*70}\n")
        
        # info.csv 찾기
        info_csv = None
        for csv in self.csv_files:
            if 'info' in csv.name.lower():
                info_csv = csv
                break
        
        if not info_csv:
            print("⚠ 메타데이터 파일(info.csv)을 찾을 수 없습니다.")
            return None
        
        try:
            df = pd.read_csv(info_csv)
            print(f"✓ 메타데이터 로드 성공: {len(df)}개 샘플")
            print(f"\n[컬럼 정보]")
            print(df.columns.tolist())
            
            # 기본 통계
            print(f"\n[기본 통계]")
            if 'style' in df.columns:
                print(f"\n1. 스타일 분포 (상위 10개):")
                style_counts = df['style'].value_counts()
                for style, count in style_counts.head(10).items():
                    print(f"   {style:20s}: {count:4d}개 ({count/len(df)*100:.1f}%)")
            
            if 'bpm' in df.columns:
                print(f"\n2. BPM 통계:")
                print(f"   평균: {df['bpm'].mean():.1f}")
                print(f"   표준편차: {df['bpm'].std():.1f}")
                print(f"   최소: {df['bpm'].min():.1f}")
                print(f"   최대: {df['bpm'].max():.1f}")
            
            if 'time_signature' in df.columns:
                print(f"\n3. 박자 분포:")
                ts_counts = df['time_signature'].value_counts()
                for ts, count in ts_counts.items():
                    print(f"   {ts}: {count}개 ({count/len(df)*100:.1f}%)")
            
            if 'duration' in df.columns:
                print(f"\n4. 길이 통계:")
                print(f"   평균: {df['duration'].mean():.1f}초")
                print(f"   표준편차: {df['duration'].std():.1f}초")
                print(f"   최소: {df['duration'].min():.1f}초")
                print(f"   최대: {df['duration'].max():.1f}초")
            
            return df
            
        except Exception as e:
            print(f"✗ 메타데이터 분석 실패: {e}")
            return None
    
    def analyze_midi_content(self, num_samples=100):
        """MIDI 파일 내용 분석"""
        if not MIDI_AVAILABLE:
            print("\n⚠ pretty_midi가 필요합니다: pip install pretty-midi")
            return None
        
        print(f"\n{'='*70}")
        print(f"MIDI 내용 분석 (샘플: {num_samples}개)")
        print(f"{'='*70}\n")
        
        # 샘플링
        sample_files = self.midi_files[:min(num_samples, len(self.midi_files))]
        
        all_notes = []
        drum_note_counts = Counter()
        durations = []
        num_notes_per_file = []
        
        print("MIDI 파일 분석 중...")
        for midi_file in sample_files:
            try:
                midi_data = pretty_midi.PrettyMIDI(str(midi_file))
                
                # 드럼 트랙 찾기
                drum_instruments = [inst for inst in midi_data.instruments if inst.is_drum]
                
                for inst in drum_instruments:
                    for note in inst.notes:
                        all_notes.append(note)
                        drum_note_counts[note.pitch] += 1
                    
                    num_notes_per_file.append(len(inst.notes))
                
                durations.append(midi_data.get_end_time())
                
            except Exception as e:
                print(f"  ⚠ {midi_file.name} 분석 실패: {e}")
                continue
        
        print(f"✓ 분석 완료: {len(sample_files)}개 파일")
        
        # 통계 출력
        print(f"\n[MIDI 통계]")
        print(f"  총 노트 수: {len(all_notes):,}개")
        print(f"  파일당 평균 노트 수: {np.mean(num_notes_per_file):.1f}개")
        print(f"  평균 길이: {np.mean(durations):.1f}초")
        
        # 드럼 노트 분포
        print(f"\n[드럼 노트 분포 (상위 15개)]")
        print(f"{'MIDI 번호':<12} {'드럼 종류':<25} {'개수':<10} {'비율'}")
        print("-" * 70)
        
        total_notes = sum(drum_note_counts.values())
        for note_num, count in drum_note_counts.most_common(15):
            drum_name = self.DRUM_NOTE_MAP.get(note_num, "Unknown")
            percentage = count / total_notes * 100
            print(f"{note_num:<12} {drum_name:<25} {count:<10,} {percentage:5.1f}%")
        
        # 9가지 클래스 매핑
        print(f"\n[9가지 타겟 클래스 매핑]")
        self._map_to_target_classes(drum_note_counts)
        
        return {
            'all_notes': all_notes,
            'drum_note_counts': drum_note_counts,
            'durations': durations,
            'num_notes_per_file': num_notes_per_file
        }
    
    def _map_to_target_classes(self, drum_note_counts):
        """MIDI 노트를 9가지 타겟 클래스로 매핑"""
        # MIDI 노트 → 타겟 클래스 매핑
        note_to_class = {
            36: 'bass_drum', 35: 'bass_drum',
            38: 'snare_drum', 40: 'snare_drum',
            42: 'hihat_closed',
            46: 'hihat_open',
            41: 'low_tom', 43: 'low_tom', 45: 'low_tom',
            47: 'mid_tom',
            48: 'high_tom', 50: 'high_tom',
            49: 'crash_cymbal', 57: 'crash_cymbal', 52: 'crash_cymbal', 55: 'crash_cymbal',
            51: 'ride_cymbal', 59: 'ride_cymbal',
        }
        
        class_counts = Counter()
        for note_num, count in drum_note_counts.items():
            target_class = note_to_class.get(note_num, 'other')
            class_counts[target_class] += count
        
        # 출력
        total = sum(class_counts.values())
        print(f"{'클래스':<20} {'개수':<10} {'비율'}")
        print("-" * 40)
        
        for cls in self.TARGET_CLASSES:
            count = class_counts.get(cls, 0)
            percentage = count / total * 100 if total > 0 else 0
            print(f"{cls:<20} {count:<10,} {percentage:5.1f}%")
        
        # Other
        other_count = class_counts.get('other', 0)
        other_percentage = other_count / total * 100 if total > 0 else 0
        print(f"{'other':<20} {other_count:<10,} {other_percentage:5.1f}%")
    
    def visualize_statistics(self, metadata_df=None, midi_stats=None):
        """통계 시각화"""
        print(f"\n{'='*70}")
        print("통계 시각화 생성 중...")
        print(f"{'='*70}\n")
        
        # 한글 폰트 설정 (Windows)
        try:
            plt.rcParams['font.family'] = 'Malgun Gothic'
            plt.rcParams['axes.unicode_minus'] = False
        except:
            print("⚠ 한글 폰트를 설정할 수 없습니다.")
        
        fig = plt.figure(figsize=(20, 12))
        
        # 1. 스타일 분포
        if metadata_df is not None and 'style' in metadata_df.columns:
            ax1 = plt.subplot(2, 3, 1)
            style_counts = metadata_df['style'].value_counts().head(15)
            style_counts.plot(kind='barh', ax=ax1, color='skyblue')
            ax1.set_title('스타일 분포 (상위 15개)', fontsize=14, fontweight='bold')
            ax1.set_xlabel('샘플 수')
            ax1.grid(axis='x', alpha=0.3)
        
        # 2. BPM 분포
        if metadata_df is not None and 'bpm' in metadata_df.columns:
            ax2 = plt.subplot(2, 3, 2)
            metadata_df['bpm'].hist(bins=50, ax=ax2, color='lightgreen', edgecolor='black')
            ax2.set_title('BPM 분포', fontsize=14, fontweight='bold')
            ax2.set_xlabel('BPM')
            ax2.set_ylabel('샘플 수')
            ax2.axvline(metadata_df['bpm'].mean(), color='red', linestyle='--', 
                       label=f"평균: {metadata_df['bpm'].mean():.1f}")
            ax2.legend()
            ax2.grid(alpha=0.3)
        
        # 3. 길이 분포
        if metadata_df is not None and 'duration' in metadata_df.columns:
            ax3 = plt.subplot(2, 3, 3)
            metadata_df['duration'].hist(bins=50, ax=ax3, color='lightcoral', edgecolor='black')
            ax3.set_title('음원 길이 분포', fontsize=14, fontweight='bold')
            ax3.set_xlabel('길이 (초)')
            ax3.set_ylabel('샘플 수')
            ax3.axvline(metadata_df['duration'].mean(), color='red', linestyle='--',
                       label=f"평균: {metadata_df['duration'].mean():.1f}초")
            ax3.legend()
            ax3.grid(alpha=0.3)
        
        # 4. 드럼 노트 분포
        if midi_stats and 'drum_note_counts' in midi_stats:
            ax4 = plt.subplot(2, 3, 4)
            top_notes = dict(midi_stats['drum_note_counts'].most_common(15))
            note_labels = [f"{note}\n{self.DRUM_NOTE_MAP.get(note, 'Unknown')[:15]}" 
                          for note in top_notes.keys()]
            
            bars = ax4.bar(range(len(top_notes)), list(top_notes.values()), 
                          color='mediumpurple', edgecolor='black')
            ax4.set_xticks(range(len(top_notes)))
            ax4.set_xticklabels(note_labels, rotation=45, ha='right', fontsize=9)
            ax4.set_title('드럼 노트 분포 (상위 15개)', fontsize=14, fontweight='bold')
            ax4.set_ylabel('노트 수')
            ax4.grid(axis='y', alpha=0.3)
        
        # 5. 파일당 노트 수 분포
        if midi_stats and 'num_notes_per_file' in midi_stats:
            ax5 = plt.subplot(2, 3, 5)
            ax5.hist(midi_stats['num_notes_per_file'], bins=50, 
                    color='orange', edgecolor='black')
            ax5.set_title('파일당 노트 수 분포', fontsize=14, fontweight='bold')
            ax5.set_xlabel('노트 수')
            ax5.set_ylabel('파일 수')
            ax5.grid(alpha=0.3)
        
        # 6. 박자 분포
        if metadata_df is not None and 'time_signature' in metadata_df.columns:
            ax6 = plt.subplot(2, 3, 6)
            ts_counts = metadata_df['time_signature'].value_counts()
            ax6.pie(ts_counts.values, labels=ts_counts.index, autopct='%1.1f%%',
                   startangle=90, colors=sns.color_palette('pastel'))
            ax6.set_title('박자 분포', fontsize=14, fontweight='bold')
        
        plt.suptitle('Groove MIDI Dataset 통계 분석', 
                    fontsize=18, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        # 저장
        output_path = Path("./groove_v2/output/data_exploration.png")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ 시각화 저장: {output_path}")
        
        plt.show()
    
    def generate_report(self, output_path="./groove_v2/output/data_exploration_report.txt"):
        """분석 리포트 생성"""
        print(f"\n{'='*70}")
        print("분석 리포트 생성 중...")
        print(f"{'='*70}\n")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("Groove MIDI Dataset 데이터 탐색 리포트\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"데이터 경로: {self.groove_dir}\n\n")
            
            f.write("[파일 개수]\n")
            f.write(f"  - 오디오 파일: {len(self.audio_files):,}개\n")
            f.write(f"  - MIDI 파일: {len(self.midi_files):,}개\n")
            f.write(f"  - CSV 파일: {len(self.csv_files):,}개\n\n")
            
            # 분석 실행
            matched_pairs = self.analyze_file_structure()
            f.write(f"\n[페어 매칭]\n")
            f.write(f"  - 매칭된 페어: {len(matched_pairs):,}개\n\n")
            
            metadata_df = self.analyze_metadata()
            
            midi_stats = self.analyze_midi_content(num_samples=100)
            
            f.write("\n" + "="*70 + "\n")
            f.write("리포트 생성 완료\n")
            f.write("="*70 + "\n")
        
        print(f"✓ 리포트 저장: {output_path}")
        
        return metadata_df, midi_stats


def main():
    """메인 실행 함수"""
    print("\n" + "="*70)
    print("Groove MIDI Dataset Explorer v2.1")
    print("="*70)
    
    try:
        # 탐색기 초기화
        explorer = GrooveDatasetExplorer(data_dir="./groove_v2/data")
        
        # 1. 파일 구조 분석
        matched_pairs = explorer.analyze_file_structure()
        
        # 2. 메타데이터 분석
        metadata_df = explorer.analyze_metadata()
        
        # 3. MIDI 내용 분석
        midi_stats = explorer.analyze_midi_content(num_samples=100)
        
        # 4. 시각화
        explorer.visualize_statistics(metadata_df, midi_stats)
        
        # 5. 리포트 생성
        explorer.generate_report()
        
        print("\n" + "="*70)
        print("✓ 데이터 탐색 완료!")
        print("="*70)
        print("\n다음 단계: python 3_1_preprocessing.py")
        
    except Exception as e:
        print(f"\n✗ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

