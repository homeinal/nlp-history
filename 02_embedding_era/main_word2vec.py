"""
2세대: 임베딩 기반 NLP
========================
Word2Vec + MLP를 사용한 IMDB 감성 분류

이 시대의 특징:
- 단어를 밀집 벡터(Dense Vector)로 표현
- 의미적으로 유사한 단어는 벡터 공간에서 가깝게 위치
- 단어의 순서는 여전히 고려하지 않음 (Mean Pooling 사용)

1세대(TF-IDF)와의 차이점:
- TF-IDF: 희소 벡터 (Sparse), 단어 빈도 기반
- Word2Vec: 밀집 벡터 (Dense), 문맥 기반 의미 표현
"""
import sys
import os
import time
import numpy as np
from typing import List, Tuple

# 프로젝트 루트 경로 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from gensim.models import Word2Vec
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from utils.dataset_loader import load_imdb_dataset
from utils.preprocessing import preprocess_texts


# =============================================
# Word2Vec 모델 학습 및 문장 벡터화
# =============================================

class Word2VecVectorizer:
    """Word2Vec을 사용한 문장 벡터화 클래스"""
    
    def __init__(self, vector_size: int = 100, window: int = 5, min_count: int = 2):
        """
        Args:
            vector_size: 임베딩 차원
            window: 문맥 윈도우 크기
            min_count: 최소 단어 빈도
        """
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.model = None
    
    def fit(self, texts: List[str]) -> 'Word2VecVectorizer':
        """Word2Vec 모델 학습"""
        # 텍스트를 단어 리스트로 변환
        sentences = [text.split() for text in texts]
        
        print(f"    Word2Vec 학습 중... (문장 수: {len(sentences)})")
        self.model = Word2Vec(
            sentences=sentences,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=4,
            epochs=10
        )
        print(f"    어휘 크기: {len(self.model.wv)}")
        return self
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """문장들을 Mean Pooling으로 벡터화"""
        vectors = []
        for text in texts:
            words = text.split()
            word_vecs = []
            for word in words:
                if word in self.model.wv:
                    word_vecs.append(self.model.wv[word])
            
            if word_vecs:
                # Mean Pooling: 단어 벡터들의 평균
                sentence_vec = np.mean(word_vecs, axis=0)
            else:
                # OOV(Out-of-Vocabulary) 처리: 0 벡터
                sentence_vec = np.zeros(self.vector_size)
            
            vectors.append(sentence_vec)
        
        return np.array(vectors)
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """학습 후 변환"""
        self.fit(texts)
        return self.transform(texts)


# =============================================
# MLP 모델 정의 (PyTorch)
# =============================================

class SentimentMLP(nn.Module):
    """감성 분류를 위한 다층 퍼셉트론"""
    
    def __init__(self, input_dim: int, hidden_dims: List[int] = [128, 64], dropout: float = 0.3):
        """
        Args:
            input_dim: 입력 벡터 차원 (Word2Vec 벡터 크기)
            hidden_dims: 은닉층 차원 리스트
            dropout: 드롭아웃 비율
        """
        super(SentimentMLP, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # 출력층 (이진 분류)
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


# =============================================
# 학습 및 평가 함수
# =============================================

def train_model(model, train_loader, criterion, optimizer, device, epochs=10):
    """모델 학습"""
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x).squeeze()
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        if (epoch + 1) % 2 == 0 or epoch == 0:
            print(f"    Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
    
    return model


def evaluate_model(model, data_loader, device):
    """모델 평가"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x).squeeze()
            preds = (outputs >= 0.5).float().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch_y.numpy())
    
    return np.array(all_preds), np.array(all_labels)


# =============================================
# 메인 실행
# =============================================

def main():
    print("=" * 60)
    print("2세대: 임베딩 기반 NLP - Word2Vec + MLP")
    print("=" * 60)
    
    # 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"\n사용 디바이스: {device}")
    
    # 하이퍼파라미터
    VECTOR_SIZE = 100      # Word2Vec 임베딩 차원
    HIDDEN_DIMS = [128, 64]  # MLP 은닉층
    BATCH_SIZE = 64
    EPOCHS = 10
    LEARNING_RATE = 0.001
    
    # 1. 데이터 로드
    print("\n[1/6] IMDB 데이터셋 로드 중...")
    (train_texts, train_labels), (test_texts, test_labels) = load_imdb_dataset()
    print(f"    학습 데이터: {len(train_texts)}개")
    print(f"    테스트 데이터: {len(test_texts)}개")
    
    # 2. 텍스트 전처리
    print("\n[2/6] 텍스트 전처리 중...")
    train_texts_clean = preprocess_texts(train_texts)
    test_texts_clean = preprocess_texts(test_texts)
    print(f"    전처리 완료!")
    
    # 3. Word2Vec 모델 학습 및 벡터화
    print("\n[3/6] Word2Vec 모델 학습 및 벡터 변환 중...")
    vectorizer = Word2VecVectorizer(vector_size=VECTOR_SIZE)
    
    start_time = time.time()
    X_train = vectorizer.fit_transform(train_texts_clean)
    X_test = vectorizer.transform(test_texts_clean)
    vectorize_time = time.time() - start_time
    
    print(f"    학습 벡터 shape: {X_train.shape}")
    print(f"    테스트 벡터 shape: {X_test.shape}")
    print(f"    벡터화 소요 시간: {vectorize_time:.2f}초")
    
    # 4. PyTorch 데이터 준비
    print("\n[4/6] PyTorch 데이터 준비 중...")
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(train_labels)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.FloatTensor(test_labels)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"    배치 수 (학습): {len(train_loader)}")
    
    # 5. MLP 모델 학습
    print("\n[5/6] MLP 모델 학습 중...")
    model = SentimentMLP(
        input_dim=VECTOR_SIZE,
        hidden_dims=HIDDEN_DIMS,
        dropout=0.3
    ).to(device)
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print(f"    모델 구조: Input({VECTOR_SIZE}) -> {HIDDEN_DIMS} -> Output(1)")
    
    start_time = time.time()
    model = train_model(model, train_loader, criterion, optimizer, device, epochs=EPOCHS)
    train_time = time.time() - start_time
    print(f"    학습 완료! 소요 시간: {train_time:.2f}초")
    
    # 6. 평가
    print("\n[6/6] 모델 평가 중...")
    
    # 학습 데이터 정확도
    train_preds, train_true = evaluate_model(model, train_loader, device)
    train_accuracy = accuracy_score(train_true, train_preds)
    
    # 테스트 데이터 정확도
    start_time = time.time()
    test_preds, test_true = evaluate_model(model, test_loader, device)
    inference_time = time.time() - start_time
    test_accuracy = accuracy_score(test_true, test_preds)
    
    # 결과 출력
    print("\n" + "=" * 60)
    print("📊 결과")
    print("=" * 60)
    print(f"\n🎯 정확도 (Accuracy)")
    print(f"    학습 데이터: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"    테스트 데이터: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    print(f"\n⏱️ 소요 시간")
    print(f"    Word2Vec 학습/벡터화: {vectorize_time:.2f}초")
    print(f"    MLP 학습: {train_time:.2f}초")
    print(f"    추론 ({len(test_texts)}개): {inference_time:.2f}초")
    
    print("\n📋 분류 리포트 (테스트 데이터)")
    print(classification_report(test_true, test_preds, 
                                target_names=['부정 (Negative)', '긍정 (Positive)']))
    
    print("📉 혼동 행렬 (Confusion Matrix)")
    cm = confusion_matrix(test_true, test_preds)
    print(f"    [[TN={cm[0][0]:5d}, FP={cm[0][1]:5d}]")
    print(f"     [FN={cm[1][0]:5d}, TP={cm[1][1]:5d}]]")
    
    # 1세대와 비교
    print("\n" + "=" * 60)
    print("📈 세대별 비교")
    print("=" * 60)
    print("""
    ┌─────────────┬────────────────┬────────────────┐
    │    세대     │      모델      │   테스트 정확도  │
    ├─────────────┼────────────────┼────────────────┤
    │   1세대     │ TF-IDF + LR    │    ~88.35%     │
    │   2세대     │ Word2Vec + MLP │    ~{:.2f}%     │
    └─────────────┴────────────────┴────────────────┘
    
    ※ 비교 분석:
    - TF-IDF는 단어의 빈도와 희소성을 기반으로 표현
    - Word2Vec은 단어의 의미적 관계를 학습한 밀집 벡터 사용
    - Mean Pooling으로 문장 벡터를 생성하면 단어 순서 정보 손실
    - 성능 차이는 데이터셋과 하이퍼파라미터에 따라 다를 수 있음
    """.format(test_accuracy * 100))
    
    # 결과 저장
    results_path = os.path.join(os.path.dirname(__file__), 'results.txt')
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("2세대: Word2Vec + MLP 결과\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"테스트 정확도: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)\n")
        f.write(f"학습 정확도: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)\n\n")
        f.write(f"하이퍼파라미터:\n")
        f.write(f"  - Word2Vec 벡터 크기: {VECTOR_SIZE}\n")
        f.write(f"  - MLP 은닉층: {HIDDEN_DIMS}\n")
        f.write(f"  - 배치 크기: {BATCH_SIZE}\n")
        f.write(f"  - 에폭: {EPOCHS}\n")
        f.write(f"  - 학습률: {LEARNING_RATE}\n\n")
        f.write(f"소요 시간:\n")
        f.write(f"  - 벡터화: {vectorize_time:.2f}초\n")
        f.write(f"  - 학습: {train_time:.2f}초\n")
        f.write(f"  - 추론: {inference_time:.2f}초\n\n")
        f.write("분류 리포트:\n")
        f.write(classification_report(test_true, test_preds, 
                                      target_names=['부정', '긍정']))
        f.write("\n\n1세대(TF-IDF)와의 비교:\n")
        f.write("- TF-IDF + LR: ~88.35%\n")
        f.write(f"- Word2Vec + MLP: {test_accuracy*100:.2f}%\n")
    
    print(f"\n💾 결과가 '{results_path}'에 저장되었습니다.")
    print("=" * 60)
    
    return test_accuracy


if __name__ == "__main__":
    accuracy = main()
