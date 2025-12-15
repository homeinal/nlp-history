"""
텍스트 전처리 유틸리티
- 소문자화
- HTML 태그 제거
- 특수문자 제거
- 정규화
"""
import re
from typing import List


def clean_text(text: str) -> str:
    """
    텍스트 정제 함수
    
    Args:
        text: 원본 텍스트
        
    Returns:
        정제된 텍스트
    """
    # 소문자화
    text = text.lower()
    
    # HTML 태그 제거
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # URL 제거
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    
    # 특수문자 제거 (알파벳, 숫자, 공백만 유지)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    
    # 연속된 공백을 하나로
    text = re.sub(r'\s+', ' ', text)
    
    # 앞뒤 공백 제거
    text = text.strip()
    
    return text


def preprocess_texts(texts: List[str]) -> List[str]:
    """
    텍스트 리스트 전처리
    
    Args:
        texts: 원본 텍스트 리스트
        
    Returns:
        정제된 텍스트 리스트
    """
    return [clean_text(text) for text in texts]


def remove_stopwords(text: str, stopwords: set = None) -> str:
    """
    불용어 제거
    
    Args:
        text: 입력 텍스트
        stopwords: 불용어 집합 (None이면 기본 영어 불용어 사용)
        
    Returns:
        불용어가 제거된 텍스트
    """
    if stopwords is None:
        # 기본 영어 불용어
        stopwords = {
            'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
            'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
            'dare', 'ought', 'used', 'i', 'me', 'my', 'myself', 'we', 'our',
            'ours', 'ourselves', 'you', 'your', 'yours', 'yourself', 'yourselves',
            'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself', 'it',
            'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
            'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those',
            'am', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does',
            'did', 'doing', 'a', 'an', 'the', 'as', 'if', 'each', 'how', 'all',
            'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no',
            'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very'
        }
    
    words = text.split()
    filtered_words = [word for word in words if word.lower() not in stopwords]
    return ' '.join(filtered_words)


if __name__ == "__main__":
    # 테스트
    sample_text = "<br/>This is a GREAT movie!!! I loved it... <a href='link'>Click here</a>"
    
    print("=== 텍스트 전처리 테스트 ===")
    print(f"원본: {sample_text}")
    print(f"정제 후: {clean_text(sample_text)}")
    
    cleaned = clean_text(sample_text)
    print(f"불용어 제거 후: {remove_stopwords(cleaned)}")
