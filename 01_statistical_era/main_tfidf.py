"""
1세대: 통계 기반 NLP
======================
TF-IDF + Logistic Regression을 사용한 IMDB 감성 분류

이 시대의 특징:
- 단어의 빈도(TF)와 희소성(IDF)을 기반으로 문서를 벡터화
- 통계적 기법으로 분류 수행
- 단어의 순서나 의미는 고려하지 않음
"""
import sys
import os
import time

# 프로젝트 루트 경로 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from utils.dataset_loader import load_imdb_dataset
from utils.preprocessing import preprocess_texts


def main():
    print("=" * 60)
    print("1세대: 통계 기반 NLP - TF-IDF + Logistic Regression")
    print("=" * 60)
    
    # 1. 데이터 로드
    print("\n[1/5] IMDB 데이터셋 로드 중...")
    (train_texts, train_labels), (test_texts, test_labels) = load_imdb_dataset()
    print(f"    학습 데이터: {len(train_texts)}개")
    print(f"    테스트 데이터: {len(test_texts)}개")
    
    # 2. 텍스트 전처리
    print("\n[2/5] 텍스트 전처리 중...")
    train_texts_clean = preprocess_texts(train_texts)
    test_texts_clean = preprocess_texts(test_texts)
    print(f"    전처리 완료!")
    print(f"    샘플: '{train_texts_clean[0][:100]}...'")
    
    # 3. TF-IDF 벡터화
    print("\n[3/5] TF-IDF 벡터화 중...")
    vectorizer = TfidfVectorizer(max_features=5000)
    
    start_time = time.time()
    X_train = vectorizer.fit_transform(train_texts_clean)
    X_test = vectorizer.transform(test_texts_clean)
    vectorize_time = time.time() - start_time
    
    print(f"    벡터 차원: {X_train.shape}")
    print(f"    벡터화 소요 시간: {vectorize_time:.2f}초")
    
    # 4. 모델 학습
    print("\n[4/5] Logistic Regression 모델 학습 중...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    
    start_time = time.time()
    model.fit(X_train, train_labels)
    train_time = time.time() - start_time
    
    print(f"    학습 완료! 소요 시간: {train_time:.2f}초")
    
    # 5. 평가
    print("\n[5/5] 모델 평가 중...")
    
    # 학습 데이터 정확도
    train_pred = model.predict(X_train)
    train_accuracy = accuracy_score(train_labels, train_pred)
    
    # 테스트 데이터 정확도
    start_time = time.time()
    test_pred = model.predict(X_test)
    inference_time = time.time() - start_time
    test_accuracy = accuracy_score(test_labels, test_pred)
    
    # 결과 출력
    print("\n" + "=" * 60)
    print("📊 결과")
    print("=" * 60)
    print(f"\n🎯 정확도 (Accuracy)")
    print(f"    학습 데이터: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"    테스트 데이터: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    print(f"\n⏱️ 소요 시간")
    print(f"    벡터화: {vectorize_time:.2f}초")
    print(f"    학습: {train_time:.2f}초")
    print(f"    추론 ({len(test_texts)}개): {inference_time:.2f}초")
    
    print("\n📋 분류 리포트 (테스트 데이터)")
    print(classification_report(test_labels, test_pred, 
                                target_names=['부정 (Negative)', '긍정 (Positive)']))
    
    print("📉 혼동 행렬 (Confusion Matrix)")
    cm = confusion_matrix(test_labels, test_pred)
    print(f"    [[TN={cm[0][0]:5d}, FP={cm[0][1]:5d}]")
    print(f"     [FN={cm[1][0]:5d}, TP={cm[1][1]:5d}]]")
    
    # 결과 저장
    results_path = os.path.join(os.path.dirname(__file__), 'results.txt')
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("1세대: TF-IDF + Logistic Regression 결과\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"테스트 정확도: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)\n")
        f.write(f"학습 정확도: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)\n\n")
        f.write(f"TF-IDF max_features: 5000\n")
        f.write(f"벡터화 시간: {vectorize_time:.2f}초\n")
        f.write(f"학습 시간: {train_time:.2f}초\n")
        f.write(f"추론 시간: {inference_time:.2f}초\n\n")
        f.write("분류 리포트:\n")
        f.write(classification_report(test_labels, test_pred, 
                                      target_names=['부정', '긍정']))
    
    print(f"\n💾 결과가 '{results_path}'에 저장되었습니다.")
    print("=" * 60)
    
    return test_accuracy


if __name__ == "__main__":
    accuracy = main()
