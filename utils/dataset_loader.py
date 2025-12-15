"""
IMDB 데이터셋 로더
- NLTK 또는 직접 다운로드를 통해 IMDB 영화 리뷰 데이터셋 로드
- 텍스트와 레이블로 분리하여 반환
"""
import os
import pickle
import tarfile
import urllib.request
from typing import Tuple, List
from pathlib import Path

# 데이터 저장 경로
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
RAW_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')

# IMDB 데이터셋 URL
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def download_imdb_dataset() -> Tuple[Tuple[List[str], List[int]], Tuple[List[str], List[int]]]:
    """
    IMDB 영화 리뷰 데이터셋을 다운로드하고 텍스트 형태로 반환
    
    Returns:
        ((train_texts, train_labels), (test_texts, test_labels))
        - texts: 리뷰 텍스트 리스트
        - labels: 0(부정) 또는 1(긍정) 레이블 리스트
    """
    # 캐시 파일 경로
    cache_path = os.path.join(PROCESSED_DIR, 'imdb_text_data.pkl')
    
    # 캐시가 있으면 로드
    if os.path.exists(cache_path):
        print("캐시된 IMDB 데이터셋을 로드합니다...")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    
    # 디렉토리 생성
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    # IMDB 데이터셋 경로
    imdb_dir = os.path.join(RAW_DIR, 'aclImdb')
    tar_path = os.path.join(RAW_DIR, 'aclImdb_v1.tar.gz')
    
    # 데이터셋 다운로드
    if not os.path.exists(imdb_dir):
        if not os.path.exists(tar_path):
            print("IMDB 데이터셋을 다운로드합니다... (약 84MB)")
            print(f"URL: {IMDB_URL}")
            urllib.request.urlretrieve(IMDB_URL, tar_path, reporthook=_download_progress)
            print("\n다운로드 완료!")
        
        print("압축 해제 중...")
        with tarfile.open(tar_path, 'r:gz') as tar:
            tar.extractall(RAW_DIR)
        print("압축 해제 완료!")
    
    # 데이터 로드
    print("리뷰 파일을 읽는 중...")
    train_texts, train_labels = _load_reviews(os.path.join(imdb_dir, 'train'))
    test_texts, test_labels = _load_reviews(os.path.join(imdb_dir, 'test'))
    
    # 캐시 저장
    with open(cache_path, 'wb') as f:
        pickle.dump(((train_texts, train_labels), (test_texts, test_labels)), f)
    print(f"데이터셋을 캐시에 저장했습니다: {cache_path}")
    
    print(f"학습 데이터: {len(train_texts)}개, 테스트 데이터: {len(test_texts)}개")
    
    return (train_texts, train_labels), (test_texts, test_labels)


def _download_progress(block_num, block_size, total_size):
    """다운로드 진행률 표시"""
    downloaded = block_num * block_size
    percent = min(100, downloaded * 100 / total_size)
    print(f"\r다운로드 진행률: {percent:.1f}%", end='', flush=True)


def _load_reviews(data_dir: str) -> Tuple[List[str], List[int]]:
    """
    지정된 디렉토리에서 리뷰 파일들을 로드
    
    Args:
        data_dir: train 또는 test 디렉토리 경로
        
    Returns:
        (texts, labels) 튜플
    """
    texts = []
    labels = []
    
    # 긍정 리뷰 로드 (pos 폴더)
    pos_dir = os.path.join(data_dir, 'pos')
    if os.path.exists(pos_dir):
        for filename in sorted(os.listdir(pos_dir)):
            if filename.endswith('.txt'):
                filepath = os.path.join(pos_dir, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    texts.append(f.read())
                    labels.append(1)  # 긍정 = 1
    
    # 부정 리뷰 로드 (neg 폴더)
    neg_dir = os.path.join(data_dir, 'neg')
    if os.path.exists(neg_dir):
        for filename in sorted(os.listdir(neg_dir)):
            if filename.endswith('.txt'):
                filepath = os.path.join(neg_dir, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    texts.append(f.read())
                    labels.append(0)  # 부정 = 0
    
    return texts, labels


def load_imdb_dataset() -> Tuple[Tuple[List[str], List[int]], Tuple[List[str], List[int]]]:
    """
    IMDB 데이터셋 로드 (다운로드 함수의 alias)
    """
    return download_imdb_dataset()


if __name__ == "__main__":
    # 테스트 실행
    (train_texts, train_labels), (test_texts, test_labels) = download_imdb_dataset()
    
    print("\n=== 데이터셋 정보 ===")
    print(f"학습 데이터 수: {len(train_texts)}")
    print(f"테스트 데이터 수: {len(test_texts)}")
    print(f"\n첫 번째 리뷰 샘플 (처음 200자):")
    print(train_texts[0][:200])
    print(f"\n레이블: {train_labels[0]} ({'긍정' if train_labels[0] == 1 else '부정'})")
