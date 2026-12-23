# train_mark3_2_0.py
# back to basic(얼리스타핑은 해도 학습 스케줄러는 웩)  
# [12:33] custom_collate 함수 위치 조정  
# 역할: 5명의 전문가 Teacher 지식을 통합하여 Student 모델(mark3.2.0)을 학습시키는 메인 스크립트

import os
import sys
import csv
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, ConcatDataset
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
import argparse
import torch.nn.functional as F

# --- 기존 경로 설정 및 모듈 import (teacher_train.py와 동일) ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UTILS_DIR = os.path.join(BASE_DIR, "utils")
sys.path.append(UTILS_DIR)

from vild_utils import normalize_mel_shape
from vild_config import AudioViLDConfig
from vild_model import SimpleAudioEncoder, ViLDTextHead
from vild_parser_teacher import AudioParser # Labeled/Unlabeled 모두 파싱 가능
from seed_utils import set_seed


# ==============================================================================
# 1. Ensemble Teacher 모델 클래스 정의
# (5명의 전문가 지식을 실시간으로 통합하는 핵심 로직)
# ==============================================================================
class EnsembleTeacher:
    def __init__(self, specialist_config, device):
        self.device = device
        self.specialists = {}
        self.text_embs = {}

        # 각 전문가별 설정 로드
        for class_name, paths in specialist_config.items():
            print(f"--- Loading specialist for '{class_name}' ---")
            # 각 전문가는 자신의 mark_version에 맞는 config를 가짐
            config = AudioViLDConfig(mark_version=paths['mark_version'])
            
            # Encoder와 Classifier Head 로드
            encoder = SimpleAudioEncoder(config).to(self.device)
            encoder.load_state_dict(torch.load(paths['encoder_path'], map_location=device))
            encoder.eval()

            classifier = ViLDTextHead(config).to(self.device)
            classifier.load_state_dict(torch.load(paths['classifier_path'], map_location=device))
            classifier.eval()

            self.specialists[class_name] = {'encoder': encoder, 'classifier': classifier}

            # 각 전문가가 사용하는 텍스트 프롬프트 및 임베딩 생성
            # 교사가 학습할 때 쓴 클래스 이름(prompt_classes)으로 문장을 만든다. 학생 쪽 이름(water_sound 등)을 쓰면
            # 교사가 학습하지 않은 문장 임베딩이 들어가 점수가 달라진다.
            text_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
            classes = paths.get('prompt_classes', config.get_classes_for_text_prompts()) # 예: ['thumping', 'others']
            prompt_texts = [f"A sound of {cls.replace('_', ' ')} in the room" for cls in classes]
            text_emb = torch.tensor(text_model.encode(prompt_texts), dtype=torch.float).to(device)
            self.text_embs[class_name] = text_emb
            print(f"  - Loaded. Classes: {classes}")

    @torch.no_grad()
    def __call__(self, unlabeled_audio_batch, student_class_map):
        """
        Unlabeled 오디오 배치에 대해 5명의 전문가 의견을 종합하여
        하나의 Soft Target(6차원 로짓)을 생성.
        """
        batch_size = unlabeled_audio_batch.size(0)
        # 최종 Soft Target (logits)을 저장할 텐서 (batch_size, 6)
        # 6개 클래스: thumping, water, drill, hammer, voice, others
        ensembled_logits = torch.zeros(batch_size, len(student_class_map)).to(self.device)
        
        # 전문가들을 서로 독립인 판단으로 보고 확률을 곱해 합친다(product of experts).
        #   P(클래스 k) ∝ p_k(대상) × Π_{j≠k} p_j(others),  P(others) ∝ Π_j p_j(others)
        # 공통 인수 Π_j p_j(others) 로 나누면 클래스 k 칸은 전문가 k 의 로그 오즈 log(p_k(대상)/p_k(others)),
        # 'others' 칸은 0 이 된다.
        # 예전에는 'others' 칸에 로짓 5개의 평균을 넣어, 대상 전문가 하나가 아주 확신하지 않으면 'others'가 이겼다.
        for class_name, models in self.specialists.items():
            # 전문가의 오디오 임베딩 추출
            region_emb = models['encoder'](unlabeled_audio_batch)
            # 전문가의 로짓 계산 (예: [B, 2] 크기, 0번이 해당 클래스, 1번이 others)
            logits = models['classifier'](region_emb, self.text_embs[class_name])

            # 해당 클래스 칸: 전문가의 로그 오즈 (두 로짓의 차 = log p(대상) - log p(others))
            target_idx = student_class_map[class_name]
            ensembled_logits[:, target_idx] = logits[:, 0] - logits[:, 1]

        # 'others' 칸은 0 (torch.zeros 로 이미 0)

        return ensembled_logits

# ==============================================================================
# 2. 새로운 데이터셋 클래스 (Labeled / Unlabeled 모두 처리)
# ==============================================================================
class SemiSupervisedDataset(Dataset):
    def __init__(self, file_path_list, parser, config, is_labeled=True):
        self.samples = []
        self.parser = parser
        self.config = config
        self.is_labeled = is_labeled
        
        if is_labeled:
            valid_labels = set(config.get_classes_for_text_prompts())

        for item in file_path_list:
            path = item['path']
            label = item.get('label') # Unlabeled 데이터는 label 키가 없을 수 있음
            
            if is_labeled and label not in valid_labels:
                continue

            try:
                # AudioParser는 오디오를 여러 세그먼트로 나눌 수 있음
                segments, _ = parser.parse_sample(path, label if is_labeled else "dummy_label")
                for seg in segments:
                    # normalize_mel_shape은 teacher_train.py에 없었지만, parser에 있으므로 추가
                    seg_normalized = normalize_mel_shape(seg) 
                    if seg_normalized is not None:
                        # Unlabeled 데이터의 레이블은 -1로 통일
                        final_label = label if is_labeled else -1
                        self.samples.append((seg_normalized, final_label))
            except Exception as e:
                print(f"[ERROR] Failed to parse {path}: {e}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

# ======================================
# [수정] DataLoader를 위한 유틸리티 함수 >> 순환관계로 인한 위치조정.
# ======================================
######  custom_collate는 teacher_train.py에서 가져옴
'''
DataLoader를 위한 커스텀 collate 함수.
배치 내의 mel-spectrogram과 라벨을 분리하고 텐서로 변환하는데... 
'''

def custom_collate(batch):
    mels, labels = zip(*batch)
    mels = torch.stack(mels, dim=0)
    return mels, list(labels)


# ==============================================================================
# 3. 메인 학습 함수
# ==============================================================================
def train_mark3_2_0(seed_value=42, mark_version="mark3.2.0"):
    set_seed(seed_value)
    
    # --- 1. 설정 및 초기화 ---
    # Student 모델(mark3.2.0)을 위한 메인 설정
    config = AudioViLDConfig(mark_version=mark_version)
    device = config.device

    # 지식 증류 파라미터 (보고서 내용 반영)
    ALPHA = 0.7  # Soft Loss 가중치
    TEMPERATURE = 4.0 # Softmax 부드럽게 만들기

    # --- 2. 데이터 준비 ---
    parser = AudioParser(config, segment_mode=True)
    
    # Labeled 데이터 로드 (보고서 3의 'Labeled Set')
    labeled_csv_path = os.path.join(BASE_DIR, "dataset_labeled.csv") # 예시 파일명
    labeled_files = []
    with open(labeled_csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            labeled_files.append(row)
    labeled_dataset = SemiSupervisedDataset(labeled_files, parser, config, is_labeled=True)

    # Unlabeled 데이터 로드 (보고서 3의 'Unlabeled Set')
    unlabeled_csv_path = os.path.join(BASE_DIR, "dataset_unlabeled.csv") # 예시 파일명
    unlabeled_files = []
    with open(unlabeled_csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            unlabeled_files.append(row)
    unlabeled_dataset = SemiSupervisedDataset(unlabeled_files, parser, config, is_labeled=False)
    
    # 두 데이터셋을 합쳐 학습 데이터로 사용
    train_dataset = ConcatDataset([labeled_dataset, unlabeled_dataset])
    
    # TODO: 실제 검증 데이터셋(Test Set)으로 val_loader 구성 필요
    # 우선 학습 데이터 일부를 임시 검증셋으로 사용
    val_size = max(1, int(0.1 * len(labeled_dataset)))
    train_size_labeled = len(labeled_dataset) - val_size
    temp_train_labeled, val_dataset = random_split(labeled_dataset, [train_size_labeled, val_size])
    
    final_train_dataset = ConcatDataset([temp_train_labeled, unlabeled_dataset])

    
    train_loader = DataLoader(final_train_dataset, batch_size=16, shuffle=True, collate_fn=custom_collate)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=custom_collate)

    # --- 3. 모델 정의 ---
    # Student 모델 (6개 클래스 분류)
    student_encoder = SimpleAudioEncoder(config).to(device)
    student_classifier = ViLDTextHead(config).to(device)
    
    # Student가 사용할 텍스트 임베딩 (6개 클래스)
    text_model_student = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    student_classes = config.get_classes_for_evaluation()
    student_prompt_texts = [f"A sound of {cls.replace('_', ' ')} in the room" for cls in student_classes]
    student_text_emb = torch.tensor(text_model_student.encode(student_prompt_texts), dtype=torch.float).to(device)
    student_label_map = config.get_target_label_map()
    
    # Ensemble Teacher 모델
    # 수정된 코드 (train_mark3_2_0.py 내부)
    specialist_config = {
        'thumping': {
            'mark_version': 'mark2.5.0',
            'encoder_path': 'best_teacher_encoder_mark2.5.0.pth',
            'classifier_path': 'best_teacher_classifier_mark2.5.0.pth',
            'prompt_classes': ['thumping', 'others']
        },
        'water_sound': {
            'mark_version': 'mark2.6.0',
            'encoder_path': 'best_teacher_encoder_mark2.6.0.pth',
            'classifier_path': 'best_teacher_classifier_mark2.6.0.pth',
            'prompt_classes': ['water', 'others']
        },
        'drill_sound': {
            'mark_version': 'mark2.7.0',
            'encoder_path': 'best_teacher_encoder_mark2.7.0.pth',
            'classifier_path': 'best_teacher_classifier_mark2.7.0.pth',
            'prompt_classes': ['construction', 'others']
        },
        'hammer_sound': {
            'mark_version': 'mark2.8.0',
            'encoder_path': 'best_teacher_encoder_mark2.8.0.pth',
            'classifier_path': 'best_teacher_classifier_mark2.8.0.pth',
            'prompt_classes': ['construction', 'others']
        },
        'human_voice': {
            'mark_version': 'mark2.9.0',
            'encoder_path': 'best_teacher_encoder_mark2.9.0.pth',
            'classifier_path': 'best_teacher_classifier_mark2.9.0.pth',
            'prompt_classes': ['daily_human', 'others']
        },
    }
    ensemble_teacher = EnsembleTeacher(specialist_config, device)

    # --- 4. 손실 함수 및 옵티마이저 ---
    hard_loss_fn = nn.CrossEntropyLoss()
    soft_loss_fn = nn.KLDivLoss(reduction='batchmean')
    optimizer = optim.Adam(list(student_encoder.parameters()) + list(student_classifier.parameters()), lr=config.learning_rate)

    best_val_loss = float('inf')
    patience = 10
    trigger_times = 0

    # --- 5. 학습 루프 ---
    print(f"[INFO] Student training (mark3.2.0) started on {device}")
    for epoch in range(config.num_epochs):
        student_encoder.train()
        student_classifier.train()
        total_loss, total_hard_loss, total_soft_loss = 0, 0, 0
        
        for mel_batch, label_batch in train_loader:
            mel = mel_batch.to(device)
            # label_batch는 숫자(-1 포함)와 문자열이 섞인 리스트
            
            optimizer.zero_grad()
            
            # Labeled 데이터 위치 (Unlabeled 는 -1)
            labeled_indices = [i for i, lbl in enumerate(label_batch) if isinstance(lbl, str)]

            # Student의 예측 (배치 전체를 한 번만 통과시킨다: BatchNorm 통계가 두 번 갱신되지 않게)
            student_region_emb_all = student_encoder(mel)
            student_logits_all = student_classifier(student_region_emb_all, student_text_emb)

            loss = 0

            # (A) Hard Loss 계산 (Labeled 데이터에 대해)
            if labeled_indices:
                labeled_labels_str = [label_batch[i] for i in labeled_indices]
                labeled_targets = torch.tensor([student_label_map[lbl] for lbl in labeled_labels_str], dtype=torch.long).to(device)

                hard_loss = hard_loss_fn(student_logits_all[labeled_indices], labeled_targets)
                loss += (1 - ALPHA) * hard_loss
                total_hard_loss += hard_loss.item()

            # (B) Soft Loss 계산 (논문 4.3: Labeled·Unlabeled 데이터 모두에 대해)
            # Teacher의 Soft Target 생성 (Logits 형태)
            teacher_logits = ensemble_teacher(mel, student_label_map)

            # KLDivLoss 계산
            soft_loss = soft_loss_fn(
                F.log_softmax(student_logits_all / TEMPERATURE, dim=1),
                F.softmax(teacher_logits / TEMPERATURE, dim=1)
            ) * (TEMPERATURE ** 2) # 손실 스케일 보정

            loss += ALPHA * soft_loss
            total_soft_loss += soft_loss.item()

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        avg_hard = total_hard_loss / len(train_loader)
        avg_soft = total_soft_loss / len(train_loader)
        # 검증 (teacher_train.py와 같은 방식: 검증 손실이 가장 낮을 때 저장, patience 에폭 동안 나아지지 않으면 멈춤)
        student_encoder.eval()
        student_classifier.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for mel_batch, label_batch in val_loader:
                mel = mel_batch.to(device)
                targets = torch.tensor([student_label_map[lbl] for lbl in label_batch], dtype=torch.long).to(device)
                val_logits = student_classifier(student_encoder(mel), student_text_emb)
                val_teacher_logits = ensemble_teacher(mel, student_label_map)
                val_soft = soft_loss_fn(
                    F.log_softmax(val_logits / TEMPERATURE, dim=1),
                    F.softmax(val_teacher_logits / TEMPERATURE, dim=1)
                ) * (TEMPERATURE ** 2)
                total_val_loss += ((1 - ALPHA) * hard_loss_fn(val_logits, targets) + ALPHA * val_soft).item()
        avg_val_loss = total_val_loss / len(val_loader)
        if not math.isfinite(avg_val_loss):
            # NaN 이면 아래 비교가 늘 거짓이라 저장이 안 되고, 지난 실행의 모델이 평가될 수 있다
            raise RuntimeError(f"[Epoch {epoch+1}] 검증 손실이 유한하지 않습니다: {avg_val_loss}")

        print(f"[Epoch {epoch+1}] Total Loss: {avg_loss:.4f} (Hard: {avg_hard:.4f}, Soft: {avg_soft:.4f}), Val Loss: {avg_val_loss:.4f}", flush=True)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                "encoder_state_dict": student_encoder.state_dict(),
                "classifier_state_dict": student_classifier.state_dict()
            }, f"student_model_{mark_version}.pth")
            print("[INFO] Model improved. Saved.")
            trigger_times = 0
        else:
            trigger_times += 1
            print(f"[INFO] Early stopping counter: {trigger_times}/{patience}")
            if trigger_times >= patience:
                print("[INFO] Early stopping triggered.")
                break

    print("Training finished.")
    # 모델은 검증 손실이 가장 낮았던 에폭에서 student_model_{mark_version}.pth 로 저장됨


if __name__ == "__main__":
    # parser 설정은 필요에 따라 추가
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--mark_version", type=str, default="mark3.2.0")
    cli_args = cli.parse_args()
    train_mark3_2_0(seed_value=cli_args.seed, mark_version=cli_args.mark_version)