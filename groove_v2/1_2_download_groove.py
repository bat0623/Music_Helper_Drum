"""
Groove MIDI Dataset 다운로드 스크립트
Version: 1.2
작성일: 2025-11-11

기능:
1. Groove MIDI Dataset 자동 다운로드
2. 압축 해제 (Windows 호환성 개선)
3. 데이터 구조 확인
4. 기본 통계 출력

변경사항 (v1.2):
- Windows에서 유효하지 않은 파일명 처리 추가
- 압축 해제 중 오류 파일 건너뛰기 기능 추가
- macOS 시스템 파일 (Icon\r) 자동 제외
"""

import os
import zipfile
import urllib.request
from pathlib import Path
import json
from tqdm import tqdm

class GrooveDatasetDownloader:
    def __init__(self, base_dir="./data"):
        """
        Groove MIDI Dataset 다운로더 초기화
        
        Args:
            base_dir: 데이터를 저장할 기본 디렉토리
        """
        self.base_dir = Path(base_dir)
        self.groove_dir = self.base_dir / "groove"
        
        # Groove MIDI Dataset URL (Google Magenta)
        self.dataset_url = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip"
        self.full_dataset_url = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0.zip"
        
        # 파일 경로
        self.zip_path = self.base_dir / "groove_dataset.zip"
        
        self._create_directories()
    
    def _create_directories(self):
        """필요한 디렉토리 생성"""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.groove_dir.mkdir(parents=True, exist_ok=True)
        print(f"✓ 디렉토리 생성: {self.groove_dir}")
    
    def download_dataset(self, full_version=True):
        """
        Groove MIDI Dataset 다운로드
        
        Args:
            full_version: True면 오디오+MIDI, False면 MIDI만
        """
        url = self.full_dataset_url if full_version else self.dataset_url
        version_name = "Full (Audio+MIDI)" if full_version else "MIDI Only"
        
        print(f"\n{'='*70}")
        print(f"Groove MIDI Dataset 다운로드 시작")
        print(f"버전: {version_name}")
        print(f"URL: {url}")
        print(f"저장 위치: {self.zip_path}")
        print(f"{'='*70}\n")
        
        # 이미 다운로드된 경우 확인
        if self.zip_path.exists():
            print("⚠ 파일이 이미 존재합니다.")
            response = input("다시 다운로드하시겠습니까? (y/n): ")
            if response.lower() != 'y':
                print("다운로드를 건너뜁니다.")
                return True
            else:
                print("기존 파일 삭제 후 재다운로드...")
                self.zip_path.unlink()
        
        try:
            # 진행률 표시와 함께 다운로드
            print("다운로드 중...")
            
            class DownloadProgressBar(tqdm):
                def update_to(self, b=1, bsize=1, tsize=None):
                    if tsize is not None:
                        self.total = tsize
                    self.update(b * bsize - self.n)
            
            with DownloadProgressBar(unit='B', unit_scale=True, 
                                     miniters=1, desc="Groove Dataset") as t:
                urllib.request.urlretrieve(
                    url, 
                    filename=self.zip_path,
                    reporthook=t.update_to
                )
            
            print(f"\n✓ 다운로드 완료: {self.zip_path}")
            file_size_mb = self.zip_path.stat().st_size / (1024 * 1024)
            print(f"  파일 크기: {file_size_mb:.2f} MB")
            return True
            
        except Exception as e:
            print(f"\n✗ 다운로드 실패: {e}")
            return False
    
    def extract_dataset(self):
        """다운로드한 데이터셋 압축 해제"""
        if not self.zip_path.exists():
            print(f"✗ 압축 파일을 찾을 수 없습니다: {self.zip_path}")
            return False
        
        print(f"\n{'='*70}")
        print("데이터셋 압축 해제 중...")
        print(f"{'='*70}\n")
        
        try:
            with zipfile.ZipFile(self.zip_path, 'r') as zip_ref:
                # 압축 파일 내용 확인
                file_list = zip_ref.namelist()
                print(f"압축 파일 내 파일 개수: {len(file_list)}개")
                
                # 진행률 표시와 함께 압축 해제
                extracted_count = 0
                skipped_count = 0
                
                for file in tqdm(file_list, desc="압축 해제"):
                    try:
                        # 파일명 정리 (Windows 호환성)
                        sanitized_name = self._sanitize_filename(file)
                        
                        # 파일명이 변경되었거나 유효하지 않으면 건너뛰기
                        if sanitized_name != file and not self._is_valid_filename(file):
                            skipped_count += 1
                            continue
                        
                        # 압축 해제
                        zip_ref.extract(file, self.base_dir)
                        extracted_count += 1
                        
                    except (OSError, zipfile.BadZipFile) as e:
                        # 개별 파일 오류는 무시하고 계속 진행
                        skipped_count += 1
                        continue
                    except Exception as e:
                        # 알 수 없는 오류도 기록하고 계속
                        skipped_count += 1
                        continue
            
            print(f"\n✓ 압축 해제 완료: {self.base_dir}")
            print(f"  - 성공: {extracted_count}개")
            print(f"  - 건너뜀: {skipped_count}개")
            
            if extracted_count > 0:
                return True
            else:
                print("✗ 유효한 파일을 추출할 수 없습니다.")
                return False
            
        except Exception as e:
            print(f"\n✗ 압축 해제 실패: {e}")
            return False
    
    def _sanitize_filename(self, filename):
        """Windows에서 유효하지 않은 문자 제거"""
        # Windows에서 금지된 문자들
        invalid_chars = '<>:"|?*\r\n\t'
        
        for char in invalid_chars:
            filename = filename.replace(char, '_')
        
        return filename
    
    def _is_valid_filename(self, filename):
        """파일명이 유효한지 확인"""
        # Windows에서 금지된 문자 확인
        invalid_chars = '<>:"|?*\r\n\t'
        
        # 파일명에 금지된 문자가 있는지 확인
        for char in invalid_chars:
            if char in filename:
                return False
        
        # Icon 파일은 건너뛰기 (macOS 시스템 파일)
        if 'Icon' in filename.split('/')[-1] and len(filename.split('/')[-1]) <= 5:
            return False
        
        return True
    
    def verify_structure(self):
        """데이터셋 구조 확인 및 통계 출력"""
        print(f"\n{'='*70}")
        print("데이터셋 구조 확인")
        print(f"{'='*70}\n")
        
        # Groove 폴더 찾기
        groove_folder = None
        for item in self.base_dir.iterdir():
            if item.is_dir() and 'groove' in item.name.lower():
                groove_folder = item
                break
        
        if not groove_folder:
            print("✗ Groove 폴더를 찾을 수 없습니다.")
            return False
        
        print(f"✓ Groove 폴더 발견: {groove_folder}")
        
        # 하위 구조 탐색
        audio_files = list(groove_folder.rglob("*.wav")) + list(groove_folder.rglob("*.mp3"))
        midi_files = list(groove_folder.rglob("*.mid")) + list(groove_folder.rglob("*.midi"))
        csv_files = list(groove_folder.rglob("*.csv"))
        
        print(f"\n[파일 통계]")
        print(f"  - 오디오 파일: {len(audio_files)}개")
        print(f"  - MIDI 파일: {len(midi_files)}개")
        print(f"  - CSV 파일: {len(csv_files)}개")
        
        # 디렉토리 구조 출력
        print(f"\n[디렉토리 구조]")
        self._print_directory_tree(groove_folder, max_depth=2)
        
        # 정보 CSV 확인
        info_csv = None
        for csv in csv_files:
            if 'info' in csv.name.lower():
                info_csv = csv
                break
        
        if info_csv:
            print(f"\n✓ 메타데이터 파일 발견: {info_csv.name}")
            self._analyze_metadata(info_csv)
        
        return True
    
    def _print_directory_tree(self, directory, prefix="", max_depth=3, current_depth=0):
        """디렉토리 트리 구조 출력"""
        if current_depth >= max_depth:
            return
        
        try:
            items = sorted(directory.iterdir(), key=lambda x: (not x.is_dir(), x.name))
            
            for i, item in enumerate(items[:10]):  # 최대 10개만 표시
                is_last = i == len(items) - 1
                current_prefix = "└── " if is_last else "├── "
                print(f"{prefix}{current_prefix}{item.name}")
                
                if item.is_dir() and current_depth < max_depth - 1:
                    extension = "    " if is_last else "│   "
                    self._print_directory_tree(
                        item, 
                        prefix + extension, 
                        max_depth, 
                        current_depth + 1
                    )
            
            if len(items) > 10:
                print(f"{prefix}... ({len(items) - 10}개 더 있음)")
                
        except PermissionError:
            print(f"{prefix}[접근 권한 없음]")
    
    def _analyze_metadata(self, csv_path):
        """메타데이터 CSV 분석"""
        try:
            import pandas as pd
            
            df = pd.read_csv(csv_path)
            print(f"\n[메타데이터 통계]")
            print(f"  - 총 샘플 수: {len(df)}개")
            
            if 'style' in df.columns:
                print(f"\n  - 스타일 분포:")
                style_counts = df['style'].value_counts()
                for style, count in style_counts.head(10).items():
                    print(f"    · {style}: {count}개")
            
            if 'bpm' in df.columns:
                print(f"\n  - BPM 통계:")
                print(f"    · 평균: {df['bpm'].mean():.1f}")
                print(f"    · 최소: {df['bpm'].min():.1f}")
                print(f"    · 최대: {df['bpm'].max():.1f}")
            
            if 'time_signature' in df.columns:
                print(f"\n  - 박자 분포:")
                ts_counts = df['time_signature'].value_counts()
                for ts, count in ts_counts.head(5).items():
                    print(f"    · {ts}: {count}개")
                    
        except ImportError:
            print("\n⚠ pandas가 설치되지 않아 메타데이터 분석을 건너뜁니다.")
        except Exception as e:
            print(f"\n⚠ 메타데이터 분석 중 오류: {e}")
    
    def cleanup_zip(self):
        """다운로드한 압축 파일 삭제"""
        if self.zip_path.exists():
            response = input("\n압축 파일을 삭제하시겠습니까? (y/n): ")
            if response.lower() == 'y':
                self.zip_path.unlink()
                print(f"✓ 압축 파일 삭제: {self.zip_path}")
            else:
                print("압축 파일을 유지합니다.")
    
    def run_full_pipeline(self, full_version=True):
        """전체 다운로드 파이프라인 실행"""
        print("\n" + "="*70)
        print("Groove MIDI Dataset 다운로드 파이프라인")
        print("="*70)
        
        # 1. 다운로드
        if not self.download_dataset(full_version):
            print("\n✗ 다운로드 실패. 프로세스를 종료합니다.")
            return False
        
        # 2. 압축 해제
        if not self.extract_dataset():
            print("\n✗ 압축 해제 실패. 프로세스를 종료합니다.")
            return False
        
        # 3. 구조 확인
        if not self.verify_structure():
            print("\n✗ 구조 확인 실패.")
        
        # 4. 정리
        self.cleanup_zip()
        
        print("\n" + "="*70)
        print("✓ 모든 작업이 완료되었습니다!")
        print("="*70)
        
        return True


def main():
    """메인 실행 함수"""
    print("\n" + "="*70)
    print("Groove MIDI Dataset Downloader v1.2")
    print("="*70)
    
    # 다운로더 초기화
    downloader = GrooveDatasetDownloader(base_dir="./groove_v2/data")
    
    # 버전 선택
    print("\n다운로드할 버전을 선택하세요:")
    print("1. Full Version (Audio + MIDI) - 약 13GB")
    print("2. MIDI Only - 약 30MB")
    
    choice = input("\n선택 (1 또는 2, 기본값=1): ").strip() or "1"
    full_version = choice == "1"
    
    # 파이프라인 실행
    success = downloader.run_full_pipeline(full_version)
    
    if success:
        print("\n다음 단계: python 2_1_data_exploration.py")
    else:
        print("\n다운로드에 실패했습니다. 다시 시도해주세요.")


if __name__ == "__main__":
    main()

