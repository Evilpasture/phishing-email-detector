"""Gradio web UI for the phishing email detector (optional `ui` extra).

Replaces the notebook's final Colab cell — no `drive.mount()`, no `!pip`,
no Colab-only sharing. Run with:  phishing-detector serve
"""

from __future__ import annotations

import os
import re

from . import pipeline
from .features import FILE_PAT, HTML_PAT, LINK_PAT, MONEY_PAT, PHONE_PAT


def build_ui(bundle: dict | None = None):
    """Build (but do not launch) the Gradio Blocks app."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            'Gradio is not installed. Install it with:  pip install -e ".[ui]"'
        ) from exc

    if bundle is None:
        bundle = pipeline.load_bundle()

    metrics = bundle.get("test_metrics") or pipeline.FALLBACK_METRICS
    acc_str = "{:.2%}".format(metrics.get("accuracy", 0.9829))
    f1_str = "{:.2%}".format(metrics.get("f1_score", 0.9770))
    auc_str = "{:.4f}".format(metrics.get("roc_auc", 0.9980))

    def check_email_ui(raw_text: str):
        if not raw_text or not raw_text.strip():
            return (
                "### Vui lòng nhập nội dung email để bắt đầu kiểm tra.",
                {"Chưa có dữ liệu": 0.0},
                "",
            )

        res = pipeline.predict_email(raw_text, bundle=bundle)
        prob_phishing = float(res["xac_suat_gia"].rstrip("%")) / 100.0
        prob_safe = max(0.0, 1.0 - prob_phishing)

        confidences = {
            "Phishing Email (Giả / Lừa đảo)": prob_phishing,
            "Safe Email (Thật / An toàn)": prob_safe,
        }

        if prob_phishing >= 0.5:
            verdict_md = (
                f"### CẢNH BÁO: {res['ket_qua']}\n"
                f"- **Mức độ rủi ro lừa đảo:** **{res['xac_suat_gia']}**\n"
                "- **Khuyến nghị:** Không nhấp vào đường dẫn lạ, không tải tệp đính "
                "kèm hoặc cung cấp thông tin cá nhân."
            )
        else:
            verdict_md = (
                f"### KẾT QUẢ: {res['ket_qua']}\n"
                f"- **Độ tin cậy an toàn:** **{prob_safe:.2%}** "
                f"(Rủi ro giả mạo: {res['xac_suat_gia']})\n"
                "- **Khuyến nghị:** Nội dung email có đặc điểm của thư trao đổi hợp lệ."
            )

        s = str(raw_text)
        counts = [
            ("Liên kết (Link / URL)", len(LINK_PAT.findall(s))),
            ("Từ khóa tiền tệ (Money)", len(MONEY_PAT.findall(s))),
            ("Tệp đính kèm (File)", len(FILE_PAT.findall(s))),
            ("Số điện thoại (Phone)", len(PHONE_PAT.findall(s))),
            ("Thẻ cấu trúc HTML", len(HTML_PAT.findall(s))),
        ]
        meta_table = (
            "**Phân tích 5 đặc trưng hành vi trích xuất từ email:**\n\n"
            "| Đặc trưng hành vi | Số lượng phát hiện |\n"
            "| :--- | :---: |\n"
            + "\n".join([f"| {name} | **{cnt}** |" for name, cnt in counts])
        )
        return verdict_md, confidences, meta_table

    with gr.Blocks(title="Hệ Thống Phát Hiện Email Lừa Đảo") as demo:
        gr.Markdown(
            "# Hệ Thống Phát Hiện Email Giả Mạo (Phishing Email Detector)\n"
            "Sử dụng mô hình **Hồi quy Logistic (Logistic Regression)** kết hợp "
            "**TF-IDF (5,000 từ)** và **5 đặc trưng hành vi** "
            f"(Accuracy: **{acc_str}**, F1-Score: **{f1_str}**, ROC-AUC: **{auc_str}**)."
        )

        with gr.Row():
            with gr.Column(scale=3):
                email_box = gr.Textbox(
                    lines=11,
                    label="Nội dung Email cần kiểm tra",
                    placeholder=(
                        "Dán toàn bộ nội dung email vào đây hoặc bấm chọn nhanh "
                        "một mẫu thử bên dưới..."
                    ),
                )
                with gr.Row():
                    clear_btn = gr.ClearButton(components=[email_box], value="Xóa trắng")
                    analyze_btn = gr.Button("Kiểm tra Email", variant="primary")

            with gr.Column(scale=2):
                verdict_output = gr.Markdown("### Kết quả phân tích sẽ hiển thị tại đây")
                prob_output = gr.Label(num_top_classes=2, label="Tỷ lệ xác suất dự đoán")
                meta_output = gr.Markdown()

        gr.Examples(
            examples=[
                [
                    "URGENT! Your account has been suspended due to unusual activity. "
                    "Click http://verify-account-security.com immediately to claim your "
                    "$2,500 bonus or call 1-800-555-0199 with invoice.zip."
                ],
                [
                    "Hi team, please find attached the meeting notes and Q3 schedule "
                    "from yesterday. Let me know if you have any feedback before Friday "
                    "afternoon. Best regards, Alex."
                ],
                [
                    "Congratulations! You have been selected to receive 5000 USD in cash "
                    "rewards. Visit www.claim-free-prize-2026.net right now before it "
                    "expires!"
                ],
            ],
            inputs=email_box,
            label="Bấm chọn nhanh Email mẫu để chạy thử",
        )

        analyze_btn.click(
            fn=check_email_ui,
            inputs=email_box,
            outputs=[verdict_output, prob_output, meta_output],
        )

    return demo


def main(share: bool | None = None, server_name: str = "0.0.0.0", server_port: int | None = None):
    """Launch the UI. `share` defaults to env PHISHING_GRADIO_SHARE (0/1)."""
    if share is None:
        share = os.environ.get("PHISHING_GRADIO_SHARE", "0") == "1"
    demo = build_ui()
    demo.launch(share=share, debug=False, server_name=server_name, server_port=server_port)


if __name__ == "__main__":
    main()
