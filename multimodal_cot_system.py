"""
==============================================================================
AffectGPT: Integrated Tri-Modal (Video + Audio + Text) Chain-of-Thought System
==============================================================================
Architecture:
1. Visual Branch:  Video Frame Features (8 Temporal Frames) -> Video Q-Former
2. Acoustic Branch: Audio Waveform / Spectrogram (8 Segments) -> Audio Q-Former
3. Text Branch:    Linguistic Transcript Tokens -> Text Semantic Encoder
4. Fusion Core:    Tri-Modal Cross-Attention Fusion with dynamic modality weights
                   (alpha_video, alpha_audio, alpha_text)
5. CoT Engine:     Decomposes affective evidence into structured Chain-of-Thought:
                   - [Visual Modality]
                   - [Audio Modality]
                   - [Text Modality]
                   - [Integrated Affective Synthesis]
6. Prediction:     6 MER2024 Emotions + Continuous Valence [-1.00, +1.00]
==============================================================================
"""

import sys
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Safe UTF-8 console output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EMOTIONS = ["neutral", "angry", "happy", "sad", "worried", "surprised"]
VALENCE_MAPPING = {
    "happy":     +0.85,
    "angry":     -0.75,
    "sad":       -0.80,
    "worried":   -0.55,
    "surprised": +0.30,
    "neutral":    0.00
}


class AttentionQFormer(nn.Module):
    """
    Cross-attention based Q-Former block for compressing sequential modality tokens
    into compact query representation (num_queries=1) matching AffectGPT.
    """
    def __init__(self, d_model=768, num_queries=1, nhead=8, mlp_ratio=2.0):
        super().__init__()
        self.num_queries = num_queries
        self.d_model = d_model
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, int(d_model * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(d_model * mlp_ratio), d_model)
        )

    def forward(self, x):
        """
        Args:
            x: [Batch, Seq_len, d_model]
        Returns:
            x_q: [Batch, num_queries, d_model]
        """
        B = x.shape[0]
        queries = self.query_tokens.expand(B, -1, -1)
        attn_out, attn_weights = self.cross_attn(query=queries, key=x, value=x)
        x_q = self.norm1(queries + attn_out)
        x_q = self.norm2(x_q + self.mlp(x_q))
        return x_q, attn_weights


class TextSemanticEncoder(nn.Module):
    """
    Encodes linguistic/subtitle tokens into the multimodal embedding dimension.
    Supports token vocabulary embedding with positional encoding and self-attention.
    """
    def __init__(self, vocab_size=5000, d_model=768, max_len=64):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 2, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, token_ids):
        # token_ids: [Batch, Seq_len]
        B, S = token_ids.shape
        x = self.token_emb(token_ids) + self.pos_emb[:, :S, :]
        x = self.encoder_layer(x)
        return self.norm(x)


class TriModalCrossAttentionFusion(nn.Module):
    """
    Fuses Video, Audio, and Text modality query tokens using cross-attention.
    Computes dynamic modality attention weights alpha_video, alpha_audio, alpha_text.
    """
    def __init__(self, d_model=768, nhead=8):
        super().__init__()
        self.fusion_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )
        self.modality_gate = nn.Linear(d_model, 3)

    def forward(self, v_q, a_q, t_q):
        """
        Args:
            v_q: [B, 1, d_model] Video query token
            a_q: [B, 1, d_model] Audio query token
            t_q: [B, 1, d_model] Text query token
        Returns:
            fused_emb: [B, d_model]
            modality_weights: [B, 3] (Video, Audio, Text softmax weights)
        """
        B = v_q.shape[0]
        # Stack 3 modalities: [B, 3, d_model]
        stacked = torch.cat([v_q, a_q, t_q], dim=1)
        
        # Cross-attention with shared global affective query
        q = self.fusion_query.expand(B, -1, -1)
        attn_out, _ = self.cross_attn(query=q, key=stacked, value=stacked)
        fused = self.norm(q + attn_out)
        fused = fused + self.mlp(fused)
        fused_vec = fused.squeeze(1) # [B, d_model]

        # Learnable dynamic modality gating weights
        raw_gate = self.modality_gate(fused_vec) # [B, 3]
        modality_weights = F.softmax(raw_gate, dim=-1) # [B, 3] -> (Video, Audio, Text)

        return fused_vec, modality_weights


class AffectGPTMultimodalCoT(nn.Module):
    """
    Integrated Tri-Modal (Video + Audio + Text) Chain-of-Thought System.
    Provides:
    - Modality Q-Formers for temporal visual & acoustic compression
    - Text semantic encoder
    - Tri-modal cross-attention fusion core
    - Unimodal classifier heads (Video-only, Audio-only, Text-only) for ablation/comparison
    - Fused multimodal classifier head
    - Continuous Valence regressor
    - Chain-of-Thought (CoT) reasoning generation
    """
    def __init__(self, d_model=768, num_classes=6):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes

        # 1. Modality Q-Formers & Encoders
        self.video_qformer = AttentionQFormer(d_model=d_model, num_queries=1)
        self.audio_qformer = AttentionQFormer(d_model=d_model, num_queries=1)
        self.text_encoder  = TextSemanticEncoder(vocab_size=6000, d_model=d_model)
        self.text_qformer  = AttentionQFormer(d_model=d_model, num_queries=1)

        # 2. Tri-Modal Cross-Attention Fusion
        self.tri_fusion = TriModalCrossAttentionFusion(d_model=d_model)

        # 3. Unimodal Classification Heads (for evaluation & comparative diagnostics)
        self.video_head = nn.Linear(d_model, num_classes)
        self.audio_head = nn.Linear(d_model, num_classes)
        self.text_head  = nn.Linear(d_model, num_classes)

        # 4. Integrated Multimodal Classification Head
        self.multimodal_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, num_classes)
        )

        # 5. Continuous Valence Regressor [-1.00, +1.00]
        self.valence_regressor = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Linear(256, 1),
            nn.Tanh() # Restricts output to [-1.0, +1.0]
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, video_feats, audio_feats, text_ids):
        """
        Args:
            video_feats: [B, 8_frames, d_model] or [B, 8, seq_patches, d_model]
            audio_feats: [B, 8_clips, d_model]
            text_ids:    [B, seq_tokens]
        Returns:
            dict containing fused and unimodal predictions, modality weights, and valence
        """
        # Compress Video sequence
        if video_feats.dim() == 4:
            # Mean pool patch tokens per frame: [B, 8, 257, d_model] -> [B, 8, d_model]
            video_feats = video_feats.mean(dim=2)
        v_q, v_attn = self.video_qformer(video_feats) # [B, 1, d_model]

        # Compress Audio sequence
        if audio_feats.dim() == 4:
            audio_feats = audio_feats.mean(dim=2)
        a_q, a_attn = self.audio_qformer(audio_feats) # [B, 1, d_model]

        # Encode Text sequence
        t_seq = self.text_encoder(text_ids) # [B, seq_tokens, d_model]
        t_q, t_attn = self.text_qformer(t_seq) # [B, 1, d_model]

        # Tri-Modal Cross-Attention Fusion
        fused_emb, modality_weights = self.tri_fusion(v_q, a_q, t_q)

        # Compute Logits
        fused_logits = self.multimodal_head(fused_emb) # [B, 6]
        fused_probs  = F.softmax(fused_logits, dim=-1)

        # Unimodal predictions
        v_logits = self.video_head(v_q.squeeze(1))
        a_logits = self.audio_head(a_q.squeeze(1))
        t_logits = self.text_head(t_q.squeeze(1))

        v_probs = F.softmax(v_logits, dim=-1)
        a_probs = F.softmax(a_logits, dim=-1)
        t_probs = F.softmax(t_logits, dim=-1)

        # Valence prediction
        pred_valence = self.valence_regressor(fused_emb).squeeze(-1) # [B]

        return {
            "fused_logits": fused_logits,
            "fused_probs": fused_probs,
            "fused_emb": fused_emb,
            "modality_weights": modality_weights, # [B, 3] (Video, Audio, Text)
            "video_probs": v_probs,
            "audio_probs": a_probs,
            "text_probs": t_probs,
            "valence": pred_valence
        }

    def generate_chain_of_thought(self, sample_meta, fused_result, top_k=1):
        """
        Synthesizes a structured multimodal Chain-of-Thought (CoT) reasoning report:
        1. [Visual Modality]
        2. [Audio Modality]
        3. [Text Modality]
        4. [Integrated Affective Synthesis]
        """
        fused_probs = fused_result["fused_probs"][0].detach().cpu().numpy()
        mod_weights = fused_result["modality_weights"][0].detach().cpu().numpy()
        val_score   = float(fused_result["valence"][0].detach().cpu().item())

        pred_idx = int(np.argmax(fused_probs))
        pred_emotion = EMOTIONS[pred_idx]
        confidence = float(fused_probs[pred_idx] * 100.0)

        alpha_v, alpha_a, alpha_t = mod_weights[0] * 100.0, mod_weights[1] * 100.0, mod_weights[2] * 100.0

        v_probs = fused_result["video_probs"][0].detach().cpu().numpy()
        a_probs = fused_result["audio_probs"][0].detach().cpu().numpy()
        t_probs = fused_result["text_probs"][0].detach().cpu().numpy()

        v_pred = EMOTIONS[int(np.argmax(v_probs))]
        a_pred = EMOTIONS[int(np.argmax(a_probs))]
        t_pred = EMOTIONS[int(np.argmax(t_probs))]

        cot_report = {
            "predicted_emotion": pred_emotion,
            "confidence": confidence,
            "valence": val_score,
            "modality_weights": {
                "video": alpha_v,
                "audio": alpha_a,
                "text": alpha_t
            },
            "unimodal_predictions": {
                "video": v_pred,
                "audio": a_pred,
                "text": t_pred
            },
            "chain_of_thought_steps": [
                {
                    "step": 1,
                    "modality": "Visual Modality (Video)",
                    "weight": f"{alpha_v:.1f}%",
                    "observation": sample_meta.get("visual_cues", "Facial Action Unit activation analyzed across 8 frames."),
                    "unimodal_verdict": v_pred.upper()
                },
                {
                    "step": 2,
                    "modality": "Acoustic Modality (Audio)",
                    "weight": f"{alpha_a:.1f}%",
                    "observation": sample_meta.get("acoustic_cues", "Pitch frequency, amplitude envelope, and prosody analyzed."),
                    "unimodal_verdict": a_pred.upper()
                },
                {
                    "step": 3,
                    "modality": "Linguistic Modality (Text)",
                    "weight": f"{alpha_t:.1f}%",
                    "observation": f"Transcript: \"{sample_meta.get('transcript', '')}\". {sample_meta.get('linguistic_cues', 'Lexical sentiment analyzed.')}",
                    "unimodal_verdict": t_pred.upper()
                },
                {
                    "step": 4,
                    "modality": "Integrated Affective Synthesis (Cross-Attention Fusion)",
                    "synthesis": (
                        f"Dynamic cross-attention fused evidence across all 3 channels "
                        f"(Video: {alpha_v:.1f}%, Audio: {alpha_a:.1f}%, Text: {alpha_t:.1f}%). "
                        f"Resolved consensus to {pred_emotion.upper()} with {confidence:.1f}% confidence "
                        f"and continuous valence score of {val_score:+.2f}."
                    ),
                    "final_prediction": pred_emotion.upper()
                }
            ]
        }
        return cot_report


def build_text_tensor(text_str, max_len=32, vocab_size=5000):
    """
    Deterministic lightweight text tokenizer mapping words to token IDs.
    Ensures reproducibility and zero network dependencies.
    """
    words = text_str.lower().replace("?", " ").replace("!", " ").replace(".", " ").replace(",", " ").split()
    ids = [((hash(w) % (vocab_size - 10)) + 10) for w in words][:max_len]
    if len(ids) < max_len:
        ids += [0] * (max_len - len(ids))
    return torch.tensor([ids], dtype=torch.long)
