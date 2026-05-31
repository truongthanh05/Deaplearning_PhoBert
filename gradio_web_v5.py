# ============================================================
# PHOBERT TOXIC COMMENT WEB - FACEBOOK UI V3
# Local Windows / Google Colab
# ============================================================

import os
import re
import html
from pathlib import Path

import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ============================================================
# 1. CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Cách 1: nếu folder model cùng cấp với file code
# MODEL_DIR = str(BASE_DIR / "phobert-toxic-improved-full-best")

# Cách 2: nếu muốn dùng đường dẫn Windows cố định, bỏ comment dòng dưới:
MODEL_DIR = r"C:\Users\truon\Downloads\drive-download-20260528T162510Z-3-001\phobert-toxic-improved-hardcase-best-v2\phobert-toxic-improved-hardcase-best"

MAX_LENGTH = 128
TOXIC_SUM_THRESHOLD = 0.40

ID2LABEL = {
    0: "CLEAN",
    1: "OFFENSIVE",
    2: "HATE",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = None
tokenizer = None
segmenter = None
SEGMENTER_READY = False


# ============================================================
# 2. LOAD MODEL
# ============================================================

def load_model_once():
    global model, tokenizer

    if model is not None and tokenizer is not None:
        return

    if not os.path.isdir(MODEL_DIR):
        raise FileNotFoundError(
            f"Không tìm thấy MODEL_DIR: {MODEL_DIR}\n"
            "Hãy kiểm tra đường dẫn model."
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(DEVICE)
    model.eval()

    print("Load model OK")
    print("MODEL_DIR:", MODEL_DIR)
    print("DEVICE:", DEVICE)
    print("id2label:", model.config.id2label)


def load_segmenter_once():
    global segmenter, SEGMENTER_READY

    if SEGMENTER_READY:
        return

    try:
        import py_vncorenlp

        vncorenlp_dir = str(BASE_DIR / "vncorenlp")
        os.makedirs(vncorenlp_dir, exist_ok=True)

        if not os.path.exists(os.path.join(vncorenlp_dir, "VnCoreNLP-1.2.jar")):
            py_vncorenlp.download_model(save_dir=vncorenlp_dir)

        segmenter = py_vncorenlp.VnCoreNLP(
            annotators=["wseg"],
            save_dir=vncorenlp_dir
        )

        SEGMENTER_READY = True
        print("Load VnCoreNLP OK")

    except Exception as e:
        SEGMENTER_READY = False
        segmenter = None
        print("Không load được VnCoreNLP, fallback raw text.")
        print("Lỗi:", repr(e))


# ============================================================
# 3. PREPROCESS + PREDICT
# ============================================================

def normalize_light(text: str) -> str:
    text = str(text).replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_segment(text: str) -> str:
    text = normalize_light(text)
    if not text:
        return ""

    if SEGMENTER_READY and segmenter is not None:
        try:
            return " ".join(segmenter.word_segment(text))
        except Exception as e:
            print("Lỗi word_segment, fallback raw text:", repr(e))
            return text

    return text


def predict_core(raw_text: str) -> dict:
    load_model_once()
    load_segmenter_once()

    raw_text = normalize_light(raw_text)

    if not raw_text:
        return {
            "raw_text": "",
            "processed_text": "",
            "label_id": None,
            "label_name": "EMPTY",
            "confidence": 0.0,
            "probabilities": {"CLEAN": 0.0, "OFFENSIVE": 0.0, "HATE": 0.0},
            "toxic_sum": 0.0,
        }

    processed_text = word_segment(raw_text)

    inputs = tokenizer(
        processed_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()

    label_id = int(torch.argmax(logits, dim=-1).item())
    label_name = ID2LABEL.get(label_id, str(label_id))
    confidence = float(probs[label_id])

    return {
        "raw_text": raw_text,
        "processed_text": processed_text,
        "label_id": label_id,
        "label_name": label_name,
        "confidence": confidence,
        "probabilities": {
            "CLEAN": float(probs[0]),
            "OFFENSIVE": float(probs[1]),
            "HATE": float(probs[2]),
        },
        "toxic_sum": float(probs[1] + probs[2]),
    }


# ============================================================
# 4. HTML
# ============================================================

def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def safe_text(s: str) -> str:
    return html.escape(str(s))


def count_words(text: str) -> int:
    """
    Đếm số từ đơn giản cho comment.
    Dùng để tránh trường hợp câu quá ngắn nhưng model đang phân vân toxic.
    """
    text = normalize_light(text)
    return len(re.findall(r"\S+", text))


def result_chip(label: str) -> str:
    cls = {
        "CLEAN": "chip-clean",
        "OFFENSIVE": "chip-off",
        "HATE": "chip-hate",
        "EMPTY": "chip-empty",
    }.get(label, "chip-empty")
    return f'<span class="result-chip {cls}">{label}</span>'


def render_probability_cards(result: dict) -> str:
    if result["label_id"] is None:
        return """
        <div class="empty-result">
            <div class="empty-icon">⌕</div>
            <b>Chưa có kết quả</b>
            <span>Nhập bình luận và bấm phân tích.</span>
        </div>
        """

    probs = result["probabilities"]

    def card(label_id, label_name, value, cls):
        width = max(2, min(100, value * 100))
        return f"""
        <div class="prob-card {cls}">
            <div class="prob-row">
                <span>Nhãn {label_id}</span>
                <b>{pct(value)}</b>
            </div>
            <div class="prob-label">{label_name}</div>
            <div class="prob-line"><i style="width:{width:.2f}%"></i></div>
        </div>
        """

    return f"""
    <div class="result-box">
        <div class="result-top">
            <div>
                <span class="muted-small">Dự đoán</span>
                {result_chip(result["label_name"])}
            </div>
            <div class="confidence">Tin cậy: <b>{pct(result["confidence"])}</b></div>
        </div>

        <div class="prob-grid">
            {card(0, "CLEAN", probs["CLEAN"], "prob-clean")}
            {card(1, "OFFENSIVE", probs["OFFENSIVE"], "prob-off")}
            {card(2, "HATE", probs["HATE"], "prob-hate")}
        </div>
    </div>
    """


def mini_prob_html(result: dict) -> str:
    probs = result["probabilities"]
    return f"""
    <div class="mini-probs">
        <span>0: <b>{pct(probs["CLEAN"])}</b></span>
        <span>1: <b>{pct(probs["OFFENSIVE"])}</b></span>
        <span>2: <b>{pct(probs["HATE"])}</b></span>
    </div>
    """


def render_warning(result: dict, kind: str) -> str:
    if result["label_id"] is None:
        return """
        <div class="inline-alert alert-warn">
            <b>Chưa nhập nội dung</b>
            <span>Vui lòng nhập bình luận trước khi đăng.</span>
        </div>
        """

    if kind == "short_context":
        return f"""
        <div class="inline-alert alert-context">
            <b>Cần nhập thêm ngữ cảnh</b>
            <span>Câu bình luận hơi ngắn trong khi model đang phân vân. Vui lòng nhập ít nhất 5 từ để hệ thống kiểm tra chính xác hơn.</span>
            {mini_prob_html(result)}
        </div>
        """

    if kind == "label1":
        return f"""
        <div class="floating-toast toast-warning-auto">
            <b>⚠️ Cần sửa bình luận</b>
            <span>Bình luận có dấu hiệu công kích hoặc xúc phạm.</span>
        </div>

        <div class="inline-alert alert-warn">
            <b>Cần sửa bình luận</b>
            <span>Nội dung có dấu hiệu công kích hoặc xúc phạm. Bình luận chưa được đăng.</span>
            {mini_prob_html(result)}
        </div>
        """

    if kind == "threshold":
        return f"""
        <div class="inline-alert alert-warn">
            <b>Cần xem lại bình luận</b>
            <span>OFFENSIVE + HATE = {pct(result["toxic_sum"])} ≥ 40%. Bình luận chưa được đăng.</span>
            {mini_prob_html(result)}
        </div>
        """

    return ""

def render_hate_modal(result: dict) -> str:
    return f"""
    <div class="blocked-alert">
        <div class="blocked-head">
            <div class="blocked-icon">!</div>
            <div class="blocked-body">
                <div class="blocked-title">Bình luận đã bị chặn</div>
                <div class="blocked-text">
                    Nội dung có dấu hiệu độc hại nghiêm trọng. Hệ thống không cho phép đăng bình luận này.
                    Bạn có thể đóng cảnh báo rồi sửa lại nội dung trong ô nhập.
                </div>
            </div>
            <div class="blocked-x">×</div>
        </div>
        {mini_prob_html(result)}
        <div class="blocked-note">Bấm nút <b>× Thoát cảnh báo</b> bên dưới để ẩn thông báo. Nội dung đã nhập vẫn được giữ nguyên.</div>
    </div>
    """

def render_comments(comments):
    if not comments:
        return '<div class="no-comments">Chưa có bình luận nào.</div>'

    items = []
    for c in comments:
        items.append(f"""
        <div class="fb-comment">
            <div class="fb-comment-avatar">T</div>
            <div class="fb-comment-content">
                <div class="fb-comment-bubble">
                    <div class="fb-comment-name">Truong Thanh</div>
                    <div class="fb-comment-text">{safe_text(c)}</div>
                </div>
                <div class="fb-comment-actions">Thích · Phản hồi · Vừa xong</div>
            </div>
        </div>
        """)
    return "\n".join(items)


def render_fb_post(comments):
    return f"""
    <div class="fb-wrap">
        <div class="fb-post">
            <div class="fb-head">
                <div class="fb-page-avatar">A</div>
                <div>
                    <div class="fb-page-name">AI Moderation Demo</div>
                    <div class="fb-meta">Vừa xong · 🌐</div>
                </div>
                <div class="fb-more">•••</div>
            </div>

            <div class="fb-text">
                Hệ thống demo kiểm duyệt bình luận tiếng Việt bằng PhoBERT.
                Hãy thử viết bình luận bên dưới.
            </div>

            <div class="fb-photo">
                <div>
                    <div class="fb-photo-title">PhoBERT Toxic Comment Detection</div>
                    <div class="fb-photo-sub">CLEAN · OFFENSIVE · HATE</div>
                </div>
            </div>

            <div class="fb-counts">
                <span>👍 128</span>
                <span>{len(comments)} bình luận</span>
            </div>

            <div class="fb-actions">
                <button>👍 Thích</button>
                <button>💬 Bình luận</button>
                <button>↗ Chia sẻ</button>
            </div>

            <div class="fb-comment-list">
                {render_comments(comments)}
            </div>
        </div>
    </div>
    """


# ============================================================
# 5. EVENTS
# ============================================================

def run_model_test(text):
    result = predict_core(text)
    return render_probability_cards(result)


def submit_comment(comment_text, comments_state):
    if comments_state is None:
        comments_state = []

    result = predict_core(comment_text)

    if result["label_id"] is None:
        return (
            comment_text,
            render_warning(result, "empty"),
            render_fb_post(comments_state),
            comments_state,
            gr.update(visible=True),
        )

    label_id = result["label_id"]
    toxic_sum = result["toxic_sum"]
    word_count = count_words(comment_text)

    # Bước kiểm tra ngữ cảnh trước khi đưa ra quyết định cuối:
    # Nếu model đang phân vân toxic ở vùng 30% - 70% mà câu quá ngắn (< 5 từ),
    # yêu cầu người dùng nhập thêm để đủ ngữ cảnh.
    if 0.30 < toxic_sum < 0.70 and word_count < 5:
        return (
            comment_text,
            render_warning(result, "short_context"),
            render_fb_post(comments_state),
            comments_state,
            gr.update(visible=True),
        )

    # Nhãn 2: chặn, hiện cảnh báo, giữ nguyên text.
    if label_id == 2:
        return (
            comment_text,
            render_hate_modal(result),
            render_fb_post(comments_state),
            comments_state,
            gr.update(visible=True),
        )

    # Nhãn 1: cảnh báo sửa, không đăng, giữ nguyên text.
    if label_id == 1:
        return (
            comment_text,
            render_warning(result, "label1"),
            render_fb_post(comments_state),
            comments_state,
            gr.update(visible=True),
        )

    # Tổng nhãn 1 + 2 >= 40%: cảnh báo sửa, không đăng.
    if toxic_sum >= TOXIC_SUM_THRESHOLD:
        return (
            comment_text,
            render_warning(result, "threshold"),
            render_fb_post(comments_state),
            comments_state,
            gr.update(visible=True),
        )

    # CLEAN: đăng luôn, xóa ô nhập.
    comments_state.append(comment_text)
    return (
        "",
        "",
        render_fb_post(comments_state),
        comments_state,
        gr.update(visible=False),
    )


def clear_alert():
    return "", gr.update(visible=False)


def clear_comments():
    comments_state = []
    return render_fb_post(comments_state), comments_state, "", gr.update(visible=False)


# ============================================================
# 6. CSS
# ============================================================

CUSTOM_CSS = """
:root, .dark {
    color-scheme: light !important;

    --body-background-fill: #f0f2f5 !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #f0f2f5 !important;
    --block-background-fill: #ffffff !important;
    --input-background-fill: #ffffff !important;

    --body-text-color: #050505 !important;
    --body-text-color-subdued: #65676b !important;
    --border-color-primary: #dadde1 !important;

    --button-primary-background-fill: #0866ff !important;
    --button-primary-background-fill-hover: #075ce5 !important;
    --button-primary-text-color: #ffffff !important;
}

html, body, .gradio-container {
    background: #f0f2f5 !important;
    color: #050505 !important;
    font-family: Arial, Helvetica, sans-serif !important;
}

.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
}

footer {
    display: none !important;
}

#hero {
    padding: 20px 10px 8px 10px;
}

.hero-simple {
    background: #ffffff;
    border: 1px solid #dddfe2;
    border-radius: 14px;
    padding: 22px 24px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.06);
}

.hero-simple h1 {
    margin: 0;
    font-size: 28px;
    font-weight: 800;
    color: #050505;
}

.hero-simple p {
    margin: 8px 0 0 0;
    color: #65676b;
    font-size: 15px;
}

.modern-panel {
    background: #ffffff !important;
    border: 1px solid #dddfe2 !important;
    border-radius: 14px !important;
    padding: 18px !important;
    box-shadow: 0 2px 10px rgba(0,0,0,0.06) !important;
}

.panel-title {
    margin-bottom: 12px;
}

.panel-title h2 {
    margin: 0;
    font-size: 22px;
    color: #050505;
}

.panel-title p {
    margin: 6px 0 0 0;
    color: #65676b;
    font-size: 14px;
}

textarea, input {
    background: #ffffff !important;
    color: #050505 !important;
    border: 1px solid #ccd0d5 !important;
    border-radius: 18px !important;
    box-shadow: none !important;
}

textarea:focus, input:focus {
    border-color: #0866ff !important;
    box-shadow: 0 0 0 2px rgba(8, 102, 255, 0.12) !important;
}

button {
    border-radius: 18px !important;
    font-weight: 700 !important;
}

#send-btn button {
    min-width: 46px !important;
    width: 46px !important;
    height: 46px !important;
    border-radius: 999px !important;
    font-size: 20px !important;
    padding: 0 !important;
}

#clear-btn button {
    background: #e4e6eb !important;
    color: #050505 !important;
    border: none !important;
}

.result-box {
    margin-top: 14px;
    background: #ffffff;
    border: 1px solid #dddfe2;
    border-radius: 14px;
    padding: 16px;
}

.result-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
}

.muted-small {
    display: block;
    color: #65676b;
    font-size: 13px;
    margin-bottom: 6px;
}

.result-chip {
    display: inline-flex;
    padding: 6px 10px;
    border-radius: 999px;
    font-weight: 800;
    font-size: 13px;
}

.chip-clean {
    background: #e7f7ee;
    color: #146c43;
}

.chip-off {
    background: #fff3df;
    color: #9a4b00;
}

.chip-hate {
    background: #fde9e9;
    color: #a31313;
}

.chip-empty {
    background: #f0f2f5;
    color: #65676b;
}

.confidence {
    color: #65676b;
    background: #f0f2f5;
    border-radius: 999px;
    padding: 7px 10px;
    font-size: 13px;
}

.confidence b {
    color: #050505;
}

.prob-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
}

.prob-card {
    background: #ffffff;
    border: 1px solid #dddfe2;
    border-radius: 12px;
    padding: 12px;
}

.prob-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.prob-row span {
    color: #65676b;
    font-size: 13px;
}

.prob-row b {
    font-size: 22px;
    color: #050505;
}

.prob-label {
    font-size: 12px;
    color: #65676b;
    margin-top: 2px;
}

.prob-line {
    margin-top: 9px;
    height: 6px;
    border-radius: 999px;
    background: #edf0f3;
    overflow: hidden;
}

.prob-line i {
    display: block;
    height: 100%;
    border-radius: 999px;
}

.prob-clean .prob-line i { background: #31a24c; }
.prob-off .prob-line i { background: #f7a31b; }
.prob-hate .prob-line i { background: #e41e3f; }

.empty-result {
    background: #ffffff;
    border: 1px dashed #ccd0d5;
    border-radius: 14px;
    padding: 24px;
    text-align: center;
    color: #65676b;
}

.empty-result b {
    display: block;
    color: #050505;
    margin: 6px 0 4px 0;
}

.fb-wrap {
    display: flex;
    justify-content: center;
}

.fb-post {
    width: 100%;
    max-width: 680px;
    background: #ffffff;
    border: 1px solid #dddfe2;
    border-radius: 10px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.12);
    overflow: hidden;
}

.fb-head {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 12px 16px 6px 16px;
}

.fb-page-avatar {
    width: 40px;
    height: 40px;
    border-radius: 50%;
    background: #0866ff;
    color: white;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
}

.fb-page-name {
    color: #050505;
    font-weight: 700;
    font-size: 15px;
}

.fb-meta {
    color: #65676b;
    font-size: 12px;
    margin-top: 2px;
}

.fb-more {
    margin-left: auto;
    color: #65676b;
    font-weight: 700;
    letter-spacing: 2px;
}

.fb-text {
    padding: 8px 16px 12px 16px;
    font-size: 15px;
    line-height: 1.4;
    color: #050505;
}

.fb-photo {
    height: 270px;
    background: linear-gradient(135deg, #e8f1ff, #dbeafe);
    border-top: 1px solid #e4e6eb;
    border-bottom: 1px solid #e4e6eb;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
}

.fb-photo-title {
    color: #0f172a;
    font-size: 26px;
    font-weight: 800;
}

.fb-photo-sub {
    color: #536471;
    margin-top: 8px;
    font-size: 14px;
    font-weight: 700;
}

.fb-counts {
    display: flex;
    justify-content: space-between;
    color: #65676b;
    font-size: 13px;
    padding: 10px 16px;
}

.fb-actions {
    border-top: 1px solid #e4e6eb;
    border-bottom: 1px solid #e4e6eb;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    margin: 0 16px;
}

.fb-actions button {
    background: #ffffff !important;
    color: #65676b !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 9px 0 !important;
    font-size: 14px !important;
}

.fb-actions button:hover {
    background: #f2f3f5 !important;
}

.fb-comment-list {
    padding: 12px 16px 14px 16px;
}

.no-comments {
    color: #65676b;
    font-size: 14px;
    padding: 6px 0;
}

.fb-comment {
    display: flex;
    gap: 8px;
    margin-bottom: 9px;
}

.fb-comment-avatar {
    width: 32px;
    height: 32px;
    background: #e4e6eb;
    color: #050505;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    flex: 0 0 auto;
}

.fb-comment-content {
    max-width: calc(100% - 42px);
}

.fb-comment-bubble {
    background: #f0f2f5;
    border-radius: 18px;
    padding: 8px 12px;
    color: #050505;
}

.fb-comment-name {
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 2px;
}

.fb-comment-text {
    font-size: 14px;
    line-height: 1.35;
    word-break: break-word;
}

.fb-comment-actions {
    color: #65676b;
    font-size: 12px;
    font-weight: 700;
    margin: 3px 0 0 12px;
}

.inline-alert {
    margin-top: 10px;
    border-radius: 10px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 14px;
}

.alert-warn {
    background: #fff8e6;
    border: 1px solid #f0c36d;
    color: #664d03;
}

.mini-probs {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-top: 7px;
}

.mini-probs span {
    background: rgba(255,255,255,0.74);
    border-radius: 999px;
    padding: 4px 8px;
    font-size: 12px;
}

.modal-backdrop {
    position: fixed;
    z-index: 99999;
    inset: 0;
    background: rgba(5,5,5,0.46);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 18px;
}

.modal-card {
    width: min(420px, 92vw);
    background: #ffffff;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 20px 60px rgba(0,0,0,0.25);
    text-align: center;
    border: 1px solid #dddfe2;
}

.modal-icon {
    width: 46px;
    height: 46px;
    margin: 0 auto 12px auto;
    background: #fde9e9;
    color: #e41e3f;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 900;
    font-size: 24px;
}

.modal-title {
    font-size: 20px;
    font-weight: 800;
    color: #050505;
}

.modal-text {
    margin-top: 8px;
    color: #65676b;
    line-height: 1.45;
    font-size: 14px;
}

#close-alert-btn button {
    margin-top: 8px !important;
    background: #e4e6eb !important;
    color: #050505 !important;
    border: none !important;
}


/* ===== Custom update: font + alert UX ===== */
html, body, .gradio-container {
    font-family: "Segoe UI", Arial, Helvetica, sans-serif !important;
}

.alert-context {
    background: #eef6ff;
    border: 1px solid #9ec9ff;
    color: #174ea6;
}

.floating-toast {
    position: fixed;
    right: 24px;
    top: 24px;
    z-index: 99999;
    min-width: 280px;
    max-width: 360px;
    background: #fff8e6;
    color: #664d03;
    border: 1px solid #f0c36d;
    border-left: 5px solid #f7a31b;
    border-radius: 12px;
    padding: 12px 14px;
    box-shadow: 0 12px 30px rgba(0,0,0,0.16);
    display: flex;
    flex-direction: column;
    gap: 4px;
    animation: toastFade 4.5s ease-in-out forwards;
}

.floating-toast b {
    font-size: 14px;
}

.floating-toast span {
    font-size: 13px;
}

@keyframes toastFade {
    0% { opacity: 0; transform: translateY(-8px); }
    12% { opacity: 1; transform: translateY(0); }
    78% { opacity: 1; transform: translateY(0); }
    100% { opacity: 0; transform: translateY(-8px); pointer-events: none; }
}

.blocked-alert {
    margin-top: 10px;
    background: #fff5f5;
    border: 1px solid #f3b4b4;
    border-left: 5px solid #e41e3f;
    border-radius: 12px;
    padding: 12px 14px;
    color: #050505;
    box-shadow: 0 2px 8px rgba(228, 30, 63, 0.08);
}

.blocked-head {
    display: flex;
    gap: 10px;
    align-items: flex-start;
}

.blocked-icon {
    width: 34px;
    height: 34px;
    background: #fde9e9;
    color: #e41e3f;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 900;
    font-size: 20px;
    flex: 0 0 auto;
}

.blocked-body {
    flex: 1;
}

.blocked-title {
    font-size: 16px;
    font-weight: 800;
    color: #a31313;
}

.blocked-text {
    margin-top: 3px;
    color: #4b5563;
    line-height: 1.45;
    font-size: 14px;
}

.blocked-x {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background: #fde9e9;
    color: #a31313;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 900;
    flex: 0 0 auto;
}

.blocked-note {
    margin-top: 8px;
    font-size: 12px;
    color: #6b7280;
}

#close-alert-btn button {
    margin-top: 8px !important;
    background: #e4e6eb !important;
    color: #050505 !important;
    border: none !important;
    min-height: 38px !important;
}

@media (max-width: 760px) {
    .hero-simple h1 {
        font-size: 22px;
    }

    .prob-grid {
        grid-template-columns: 1fr;
    }

    .fb-photo {
        height: 200px;
    }

    .fb-photo-title {
        font-size: 20px;
    }
}
"""


# ============================================================
# 7. APP
# ============================================================

theme = gr.themes.Soft(
    primary_hue="blue",
    neutral_hue="slate",
    radius_size="lg",
)

with gr.Blocks(title="PhoBERT Toxic Comment Detection", theme=theme) as demo:
    gr.HTML("""
    <div id="hero">
        <div class="hero-simple">
            <h1>Kiểm duyệt bình luận độc hại tiếng Việt</h1>
            <p>Demo PhoBERT phân loại bình luận thành CLEAN, OFFENSIVE và HATE.</p>
        </div>
    </div>
    """)

    with gr.Tabs():
        with gr.Tab("Kiểm tra model"):
            with gr.Column(elem_classes=["modern-panel"]):
                gr.HTML("""
                <div class="panel-title">
                    <h2>Phân tích bình luận</h2>
                    <p>Nhập nội dung để xem xác suất của 3 nhãn.</p>
                </div>
                """)

                input_text = gr.Textbox(
                    placeholder="Nhập bình luận cần kiểm tra...",
                    lines=4,
                    show_label=False,
                )

                btn_predict = gr.Button("Phân tích", variant="primary")
                output_cards = gr.HTML(render_probability_cards({
                    "label_id": None,
                    "label_name": "EMPTY",
                    "confidence": 0.0,
                    "probabilities": {"CLEAN": 0.0, "OFFENSIVE": 0.0, "HATE": 0.0},
                    "toxic_sum": 0.0,
                }))

                btn_predict.click(
                    fn=run_model_test,
                    inputs=input_text,
                    outputs=output_cards,
                )

        with gr.Tab("Mô phỏng Facebook Comment"):
            comments_state = gr.State([])

            with gr.Column(elem_classes=["modern-panel"]):
                gr.HTML("""
                <div class="panel-title">
                    <h2>Mô phỏng kiểm duyệt bình luận</h2>
                    <p>Bình luận hợp lệ sẽ được đăng trực tiếp dưới bài viết.</p>
                </div>
                """)

                fb_post_html = gr.HTML(render_fb_post([]))

                with gr.Row():
                    comment_box = gr.Textbox(
                        placeholder="Viết bình luận...",
                        lines=2,
                        show_label=False,
                        scale=12,
                    )
                    btn_comment = gr.Button("➤", variant="primary", elem_id="send-btn", scale=1)

                with gr.Row():
                    btn_clear = gr.Button("Xóa bình luận demo", elem_id="clear-btn")
                    btn_close_alert = gr.Button("× Thoát cảnh báo", elem_id="close-alert-btn", visible=False)

                comment_status = gr.HTML()

                btn_comment.click(
                    fn=submit_comment,
                    inputs=[comment_box, comments_state],
                    outputs=[comment_box, comment_status, fb_post_html, comments_state, btn_close_alert],
                )

                btn_close_alert.click(
                    fn=clear_alert,
                    inputs=[],
                    outputs=[comment_status, btn_close_alert],
                )

                btn_clear.click(
                    fn=clear_comments,
                    inputs=[],
                    outputs=[fb_post_html, comments_state, comment_status, btn_close_alert],
                )

    gr.HTML("""
    <div style="text-align:center;color:#65676b;font-size:12px;margin:14px 0 4px 0;">
        Rule: CLEAN đăng · OFFENSIVE yêu cầu sửa · HATE chặn · OFFENSIVE + HATE ≥ 40% cảnh báo.
    </div>
    """)


# ============================================================
# 8. RUN
# ============================================================

if __name__ == "__main__":
    demo.launch(share=True, debug=True, css=CUSTOM_CSS)
