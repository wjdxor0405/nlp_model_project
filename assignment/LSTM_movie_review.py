# assignment/LSTM_movie_review.py
# 네이버 영화 리뷰 감성 분류 모델 (LSTM 기반)
# - KoNLPy 없이 정규식 기반 토크나이저 사용 (Java 불필요)
# - 데이터: ratings.txt (탭 구분, id/document/label 컬럼)

import re
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from sklearn.model_selection import train_test_split

# -----------------------------------------------
# 0. 하이퍼파라미터
# -----------------------------------------------
MAX_LEN       = 30
BATCH_SIZE    = 32
EMBED_DIM     = 64
HIDDEN_DIM    = 128
NUM_LAYERS    = 2
DROPOUT       = 0.3
LEARNING_RATE = 1e-3
EPOCHS        = 5
MIN_FREQ      = 2

# -----------------------------------------------
# 1. 데이터 로드
# -----------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df = df.dropna(subset=["document", "label"])
    df = df.drop_duplicates(subset=["document"])
    df["label"] = df["label"].astype(int)
    print(f"[데이터] 총 {len(df)}건 로드 (긍정: {df['label'].sum()}, 부정: {len(df)-df['label'].sum()})")
    return df

# -----------------------------------------------
# 2. 한국어 전처리 - KoNLPy 없는 정규식 토크나이저
#    한글 음절을 2글자 이상 단위로 n-gram 분리
# -----------------------------------------------
def clean_text(text: str) -> str:
    """한글과 공백만 남기기"""
    text = re.sub(r"[^ㄱ-ㅎㅏ-ㅣ가-힣\s]", " ", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text: str) -> list:
    """
    정규식 기반 토크나이저:
    1) 공백으로 어절 분리
    2) 각 어절에서 2~4글자 서브워드(n-gram) 생성
       → KoNLPy 없이도 형태 정보 일부 보존 가능
    """
    text = clean_text(text)
    if not text:
        return []
    tokens = []
    for word in text.split():
        if len(word) < 2:
            continue
        tokens.append(word)               # 어절 전체
        # 2~3글자 서브워드
        for n in (2, 3):
            for i in range(len(word) - n + 1):
                tokens.append(word[i:i+n])
    return tokens

# -----------------------------------------------
# 3. Vocabulary 구성
# -----------------------------------------------
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

def build_vocab(token_lists: list, min_freq: int = 2) -> dict:
    counter = Counter(t for tokens in token_lists for t in tokens)
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, freq in counter.most_common():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    print(f"[Vocabulary] {len(vocab)}개 단어 (최소 빈도: {min_freq})")
    return vocab

def tokens_to_ids(tokens: list, vocab: dict, max_len: int) -> list:
    ids = [vocab.get(t, vocab[UNK_TOKEN]) for t in tokens[:max_len]]
    ids += [vocab[PAD_TOKEN]] * (max_len - len(ids))
    return ids

# -----------------------------------------------
# 4. PyTorch Dataset
# -----------------------------------------------
class MovieReviewDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.labels    = torch.tensor(labels,    dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]

# -----------------------------------------------
# 5. LSTM 모델 정의
# -----------------------------------------------
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)  # 양방향 → *2

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        _, (hidden, _) = self.lstm(embedded)
        # 마지막 레이어 forward + backward hidden 결합
        hidden_fwd = hidden[-2]
        hidden_bwd = hidden[-1]
        combined = torch.cat([hidden_fwd, hidden_bwd], dim=1)
        return self.fc(self.dropout(combined))

# -----------------------------------------------
# 6. 학습 / 평가 함수
# -----------------------------------------------
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for seqs, labels in loader:
        seqs, labels = seqs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(seqs)
        loss = criterion(out, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (out.argmax(1) == labels).sum().item()
        total   += len(labels)
    return total_loss / total, correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for seqs, labels in loader:
            seqs, labels = seqs.to(device), labels.to(device)
            out = model(seqs)
            loss = criterion(out, labels)
            total_loss += loss.item() * len(labels)
            correct += (out.argmax(1) == labels).sum().item()
            total   += len(labels)
    return total_loss / total, correct / total

# -----------------------------------------------
# 7. 메인 실행
# -----------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    # 7-1. 데이터 로드
    df = load_data("ratings.txt")

    # 7-2. 토크나이징
    print("[전처리] 토크나이징 중...")
    df["tokens"] = df["document"].apply(tokenize)
    df = df[df["tokens"].map(len) > 0].reset_index(drop=True)
    print(f"[전처리] 유효 샘플 수: {len(df)}")

    # 7-3. Vocabulary 구성
    vocab = build_vocab(df["tokens"].tolist(), min_freq=MIN_FREQ)

    # 7-4. 정수 시퀀스 변환
    df["input_ids"] = df["tokens"].apply(lambda t: tokens_to_ids(t, vocab, MAX_LEN))

    # 7-5. Train / Test 분할 (8:2)
    X = df["input_ids"].tolist()
    y = df["label"].tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[분할] Train: {len(X_train)}, Test: {len(X_test)}")

    # 7-6. DataLoader
    train_loader = DataLoader(MovieReviewDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(MovieReviewDataset(X_test,  y_test),  batch_size=BATCH_SIZE)

    # 7-7. 모델 / 손실함수 / 옵티마이저
    model     = LSTMClassifier(len(vocab), EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

    # 7-8. 학습 루프
    print("\n[학습 시작]")
    print("-" * 60)
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        vl_loss, vl_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc:.4f} | "
              f"Val Loss: {vl_loss:.4f}, Acc: {vl_acc:.4f}")
    print("-" * 60)

    # 7-9. 최종 테스트 정확도
    _, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\n[최종 테스트 정확도] {test_acc * 100:.2f}%")

    # 7-10. 모델 저장
    import os
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/lstm_movie_review.pt")
    print("[저장] models/lstm_movie_review.pt")

    # 7-11. 추론 데모
    demo_texts = [
        "정말 재밌게 봤습니다 강추",
        "시간 낭비였다 최악의 영화",
        "배우들 연기가 너무 훌륭해요",
        "스토리가 너무 지루하고 별로였음",
    ]
    print("\n[추론 데모]")
    model.eval()
    for text in demo_texts:
        tokens = tokenize(text)
        ids    = tokens_to_ids(tokens, vocab, MAX_LEN)
        tensor = torch.tensor([ids], dtype=torch.long).to(device)
        with torch.no_grad():
            pred = model(tensor).argmax(dim=1).item()
        print(f"  {text!r:28s} → {'긍정 😊' if pred == 1 else '부정 😞'}")

if __name__ == "__main__":
    main()
