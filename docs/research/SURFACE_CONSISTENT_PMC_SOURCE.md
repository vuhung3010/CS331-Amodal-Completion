# Surface-Consistent PMC: selected source text

Captured on 2026-11-05 from the local `ChatGPT - Assess Reproduction Feasibility.html`.
Original HTML SHA-256: `a398b6d068bd7abb2e7aee9453c6796f2c486d9b5143624b2c0112f624eeed3f`.

Read [the structured research reference](../SURFACE_CONSISTENT_PMC.md) first.
This extract preserves section 3 of the original Surface-PMC proposal.

## Surface-Consistent PMC: complete source section 3

Extracted lines 388-698.

````text
3. Người 2 — Surface-Consistent PMC

3.1. Research question và limitation

Research question:

Can appearance features extracted from the visible target object guide diffusion candidate selection toward more visually consistent hidden-region reconstruction?

Đây là hướng đặc biệt thú vị vì nó tập trung vào phần mà shape prior không giải quyết được.

Ví dụ đối tượng là một chiếc áo sọc đỏ-trắng. Diffusion có thể sinh đúng hình dạng chiếc áo, nhưng phần bị che lại trở thành áo trơn màu đỏ, hoặc các sọc bị lệch.

Như vậy:
 $\text{Correct shape}
\not\Rightarrow
\text{Correct appearance}$ 
PMC sử dụng visible object trong quá trình inpainting, nhưng điều đó không có nghĩa phương pháp đã có một cơ chế chấm điểm riêng cho tính nhất quán texture/surface giữa visible và hidden regions.

3.2. Ý tưởng cốt lõi

Người 2 sẽ xây dựng một appearance consistency scorer:
 $Q_{\text{surface}}(I_k,I_{vis})$ 
Nó có nhiệm vụ xác định candidate nào có phần hidden content phù hợp nhất với những thông tin appearance mà ta đã nhìn thấy.

Phân biệt với Người 1:

- 
Người 1 nhìn vào object silhouette / geometry.

- 
Người 2 nhìn vào color, texture, pattern và transition giữa hai vùng.

Một thiết kế khả thi:
 $Q_{\text{surface}}
=
-\lambda_1L_{\text{boundary}}
-\lambda_2L_{\text{color}}
-\lambda_3L_{\text{texture}}$ 
Candidate có score lớn nhất sẽ được chọn.

3.3. Implementation chi tiết

Bước B1 — Xác định visible và generated hidden regions

Giả sử sau khi segment một candidate ta có predicted object mask  $M_k$ .

Phần object được quan sát ban đầu:
 $V=M_{visible}$ 
Phần object mới được khôi phục trong occlusion region:
 $H_k=(M_k\cap O)\setminus V$ 
Trong trường hợp có outpainting, vùng mới sinh ngoài ảnh cũng cần được đưa vào  $H_k$  sau khi căn chỉnh canvas.

Lưu ý: không lấy toàn bộ occluder mask làm hidden object, vì một phần occluder có thể che background chứ không che target.

Bước B2 — Boundary consistency

Đây là thành phần mình khuyên implement đầu tiên.

Ta tập trung vào ranh giới giữa visible object và hidden region được sinh.

Định nghĩa:
 $B_v=\operatorname{Dilate}(H_k,r)\cap V$  $B_h=\operatorname{Dilate}(V,r)\cap H_k$ 
Trong đó  $r$  là độ rộng của dải biên, ví dụ 3–8 pixels trong crop 512×512.

Minh họa các vùng cần so sánh
Hai dải sát ranh giới được dùng để kiểm tra tính liên tục về appearance.
Đổi ảnh RGB sang CIELAB để so sánh màu sắc gần hơn với cảm nhận thị giác.

Với hai dải  $B_v,B_h$ , ta có thể tính:
 $L_{\text{boundary}}
=
\frac{
\|\mu_{\text{Lab}}(B_v)-\mu_{\text{Lab}}(B_h)\|_2
}{C}$ 
Trong đó  $C$  là hệ số chuẩn hóa.

Code tối thiểu:
Python

import cv2
import numpy as np

def boundary_color_loss(
    candidate_rgb,
    visible_mask,
    hidden_mask,
    radius=5,
):
    v = visible_mask.astype(np.uint8)
    h = hidden_mask.astype(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * radius + 1, 2 * radius + 1),
    )

    visible_band = (cv2.dilate(h, kernel) > 0) & (v > 0)
    hidden_band = (cv2.dilate(v, kernel) > 0) & (h > 0)

    if not visible_band.any() or not hidden_band.any():
        return None

    lab = cv2.cvtColor(
        candidate_rgb.astype(np.uint8),
        cv2.COLOR_RGB2LAB,
    ).astype(np.float32)

    mean_visible = lab[visible_band].mean(axis=0)
    mean_hidden = lab[hidden_band].mean(axis=0)

    # Normalized Lab color distance
    return float(
        np.linalg.norm(mean_visible - mean_hidden)
        / (np.sqrt(3) * 255.0)
    )

Đây là baseline scorer, chưa phải một loss hoàn chỉnh cho surface consistency.

Hạn chế của cách so sánh trung bình màu là nó có thể phạt nhầm những thay đổi appearance tự nhiên, ví dụ áo và quần có màu khác nhau, hoặc vùng biên nằm ở chỗ có họa tiết.

Vì vậy nên cải tiến thêm bằng local patch correspondence: so sánh các patch ở hai phía ranh giới, thay vì toàn bộ hai vùng, hoặc chỉ áp dụng boundary loss khi có bằng chứng hai vùng thuộc cùng một bề mặt.

Bước B3 — Color distribution consistency

Thay vì chỉ so sánh màu trung bình, ta lấy histogram màu trong vùng visible và vùng được sinh:
 $h_v=\operatorname{Hist}(I,V)$  $h_h=\operatorname{Hist}(I_k,H_k)$ 
Sau đó:
 $L_{\text{color}}=D_{\text{hist}}(h_v,h_h)$ 
Có thể dùng Bhattacharyya distance, Jensen–Shannon divergence hoặc Wasserstein distance.

Ví dụ:
Python
loss_color = cv2.compareHist(
    hist_visible,
    hist_hidden,
    cv2.HISTCMP_BHATTACHARYYA,
)

Nên dùng histogram trong Lab hoặc HSV, normalize histogram trước khi so sánh.

Điểm yếu: màu của những bộ phận khác nhau trên cùng object không nhất thiết giống nhau. Vì vậy histogram nên là một tín hiệu phụ, không phải hard constraint.

Bước B4 — Texture / pattern consistency

Đây là phần có tiềm năng tạo contribution rõ hơn.

Màu sắc chưa đủ để mô tả texture. Hai bề mặt có thể cùng màu đỏ nhưng một bên có sọc, bên còn lại trơn.

Có ba mức độ implementation:

Mức 1 — Handcrafted texture features

Dùng Sobel gradients, Local Binary Patterns (LBP), Gabor filters hoặc gradient-orientation histograms.
 $L_{\text{texture}}=
D(T(I_{vis}),T(I_{hidden}))$ 
Rất nhẹ, dễ debug, phù hợp để xây dựng baseline.

Mức 2 — Deep visual features

Dùng pretrained DINOv2/DINOv3 hoặc VGG để trích xuất patch-level features rồi so sánh bằng cosine distance, nearest-neighbor patch similarity hoặc feature statistics.
 $F_v=E(I_{vis}),\quad F_h=E(I_{hidden})$ 
Chú ý cần masked patch features và spatial alignment phù hợp. Không nên chỉ so sánh cosine giữa embedding của hai crop toàn cục, vì các bộ phận khác nhau có thể khác nhau về ngữ nghĩa.

Mức 3 — Learned appearance compatibility scorer

Train một network nhỏ nhận các patch visible/hidden để dự đoán mức độ nhất quán appearance.

Hướng này có thể mạnh hơn nhưng cần thêm dữ liệu, training và negative-pair design. Không phải ưu tiên cho project 8 tuần.

Mình khuyên Người 2 chọn Mức 1 + một phần Mức 2. Điều này tạo được hệ thống tương đối mạnh mà không phụ thuộc vào training pipeline mới.

Bước B5 — Tổng hợp scores

Có thể định nghĩa loss:
 $\mathcal L_{\text{surface}}(I_k)
=
\lambda_b L_{\text{boundary}}(I_k)
+
\lambda_c L_{\text{color}}(I_k)
+
\lambda_t L_{\text{texture}}(I_k)$ 
Chọn candidate có loss thấp nhất:
 $\boxed{k^*=\arg\min_k\mathcal L_{\text{surface}}(I_k)}$ 
Skeleton:
Python

def select_by_surface(
    candidates,
    candidate_masks,
    visible_mask,
    occlusion_mask,
):
    scores = []

    for image, object_mask in zip(
        candidates, candidate_masks
    ):
        hidden_mask = (
            object_mask.astype(bool)
            & occlusion_mask.astype(bool)
            & ~visible_mask.astype(bool)
        )

        boundary = boundary_color_loss(
            image,
            visible_mask,
            hidden_mask,
        )

        if boundary is None:
            scores.append(float("inf"))
            continue

        color = color_histogram_loss(
            image, visible_mask, hidden_mask
        )

        texture = texture_feature_loss(
            image, visible_mask, hidden_mask
        )

        loss = (
            0.40 * boundary
            + 0.25 * color
            + 0.35 * texture
        )

        scores.append(loss)

    return int(np.argmin(scores))

Các hàm color_histogram_loss() và texture_feature_loss() cần được nhóm implement; code trên thể hiện giao diện tích hợp. Trước khi cộng, ba loss phải được normalize trên validation vì chúng có scale khác nhau. Các trọng số chỉ là giá trị khởi tạo để thử nghiệm.

Mình cũng khuyên lưu từng thành phần score riêng trong CSV để sau này phân tích:
Plain textsample_id, seed, boundary_loss, color_loss,
texture_loss, total_loss, selected
3.4. Phiên bản nâng cao: Surface-Guided Diffusion

Trong phiên bản reranking:
 $\text{Diffusion}\rightarrow K\text{ outputs}\rightarrow\text{Select}$ 
Surface features chỉ được dùng sau khi diffusion hoàn thành.

Một cải tiến sâu hơn là đưa appearance information vào chính quá trình denoising:
 $\epsilon_{\text{guided}}
=
\epsilon_\theta(z_t,t,c)
-
\eta_t\nabla_{z_t}\mathcal L_{\text{surface}}$ 
Đây là dạng conceptual gradient guidance, không phải một thay đổi có thể áp dụng trực tiếp cho custom PMC pipeline mà không sửa scheduler/denoising logic.

Với hướng này, ta cần:

- 
Tạo appearance loss differentiable trong latent hoặc decoded image space.

- 
Chỉ áp dụng gradient lên vùng có thể sinh.

- 
Giữ nguyên visible region.

- 
Đảm bảo mixed-context compositing và scheduler vẫn hoạt động.

- 
Kiểm tra chi phí VRAM và gradient stability.

Ngoài ra có thể nghiên cứu reference-image conditioning qua image adapter, nhưng việc tích hợp adapter vào custom inpainting pipeline của PMC có thể cần sửa UNet attention processors.

Đây là extension có độ rủi ro cao hơn nhiều so với reranking. Với thời lượng 8 tuần, không nên bắt đầu từ hướng này.

3.5. Experiments riêng cho Người 2

 | 
Experiment
 | 
Mục đích

 | 
PMC baseline, K=1
 | 
Mốc ban đầu

 | 
PMC random candidate, K=4
 | 
Đối chứng cùng ngân sách sampling

 | 
PMC + boundary score
 | 
Kiểm tra đóng góp của seam consistency

 | 
PMC + color + boundary
 | 
Kiểm tra consistency của màu

 | 
PMC + texture + boundary
 | 
Kiểm tra texture guidance

 | 
PMC + full surface scorer
 | 
Phương pháp chính

Metrics: hidden-region LPIPS/DreamSim, masked color/texture discrepancy, tỷ lệ seam artifacts và một tập human preference evaluation.

Tiêu chí thành công: phương pháp nâng chất lượng appearance của hidden region so với control cùng số candidates, đồng thời không làm giảm shape plausibility.
````
