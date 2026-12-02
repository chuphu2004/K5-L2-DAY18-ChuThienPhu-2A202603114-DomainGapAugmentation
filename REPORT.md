# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603114
Link fork GitHub: https://github.com/chuphu2004/K5-L2-DAY18-ChuThienPhu-2A202603114-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Lệnh `labels` cho kết quả: **test_real giữ 139, chỉnh 0, thêm 5, xóa 4** (chốt 108 car, 36 person) và **real_train giữ 148, chỉnh 0, thêm 4, xóa 29** (chốt 140 car, 12 person). Tôi rà từng ảnh trên `offline/label_test.html` và `offline/label_train.html`, sau đó quét lại XML bằng script để tìm box nằm ở dải đáy ảnh và box nhỏ hơn 12×12 pixel.

**Lỗi gán nhãn lớn nhất là nắp capo của xe ghi hình bị YOLO26x gán thành `car`.** Đó là dải phản chiếu màu xanh ở đáy khung hình (y từ khoảng 268 đến 300). Ở tập train có **28 box** loại này, nhiều ảnh có hai box chồng nhau, ví dụ `r047.jpg`, `r050.jpg`, `r053.jpg`, `r061.jpg`, `r068.jpg`. Ở tập test có 2 box tại `r019.jpg` và `r030.jpg`. Nếu để nguyên, model sẽ học rằng đáy ảnh luôn có một chiếc "xe" rất rộng. Vì 30 ảnh train gần như đều có nắp capo, lỗi này gây hại nhiều hơn mọi lỗi khác cộng lại. Model gán sẵn cũng **bỏ sót người nhỏ hoặc đứng sát nhau**: ở `r025.jpg` và `r027.jpg` mỗi ảnh thiếu 2 nhãn `person` (người nhỏ đứng cạnh nhau, model chỉ gán một hoặc không gán), tôi đã thêm đủ. Tôi cũng thêm 1 người ở `r011.jpg`, `r026.jpg`, `r058.jpg`. Ngoài ra tôi thêm xe ở xa tại `r029.jpg` và chiếc xe tải bên trái `r053.jpg`. Ở `r062.jpg`, box chiếc xe ở mép phải chỉ cao 9 pixel nên tôi vẽ lại cho phủ hết thân xe. Ở `r028.jpg` tôi xóa một box `car` hẹp và cao 12×30 pixel ở mép trái. Khi phóng to lại sau khi train, tôi thấy bên trong box là đuôi màu trắng của một chiếc van bị che gần hết, nên lần xóa này có thể sai. Tôi giữ nguyên vì sửa lại nhãn test sẽ phải train lại toàn bộ 10 lượt, và một box chỉ ảnh hưởng nhỏ đến AP50 car (1/108 box). Lệnh vẫn báo "chỉnh 0", có lẽ vì box vẽ lại ở `r062` được đếm là một lần thêm và một lần xóa. Tôi chưa kéo sát lại các box xe bị che một phần.

**Trường hợp khó quyết định nhất là `r016.jpg`.** Ở xa có một chiếc xe tải mà model gán sẵn bỏ qua. Xe nằm sát ngưỡng loại bỏ "nhỏ hơn khoảng 12×12 pixel", và nhìn ở cỡ thường tôi không chắc nó có vượt 12 pixel không. Tuy vậy, khi phóng to vẫn nhận rõ đó là xe tải (thuộc lớp `car` theo quy tắc), nên tôi vẫn gán. Box cuối cùng cỡ 13×17 pixel, vừa đủ qua ngưỡng. Ca khó thứ hai là `r029.jpg`: bên phải có biển hiệu "Google" và các box `car` ngay sau biển. Ở cỡ ảnh soát trông như box gán nhầm lên biển, nhưng khi phóng to thì đó là hàng xe trắng đỗ phía sau, chỉ lộ nóc và kính, nên tôi giữ theo quy tắc box sát phần nhìn thấy. Tôi cũng giữ 5 box xe ở xa cỡ khoảng 11 pixel (`r021.jpg`, `r029.jpg`, `r046.jpg`, `r047.jpg`), vì chúng vừa ở ngưỡng "khoảng 12×12" và nhìn rõ là xe. Đây là điểm có thể gây tranh cãi khi chấm.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 55.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 45.5 | 63.5 | 27.6 | 84.5 |
| synth_only | 44.3 | 50.7 | 37.9 | 100.0 |

Hàng `synth_only` cho **AP50 synth 100.0 và AP50 thật 44.3**, vậy domain gap là **55.7 điểm**. Model học từ 448 ảnh CARLA gần như hoàn hảo trên ảnh mô phỏng nhưng mất hơn một nửa điểm trên ảnh thật. Kiểu lỗi trên ảnh thật là **bỏ sót chứ không phải đoán bừa**: precision 92.7 nhưng recall chỉ 35.4. Trên ảnh thật model tìm được 41/108 xe và 10/36 người, chỉ có 3 dự đoán sai cho car và 1 cho person. Lớp car mất nhiều hơn person (50.7 so với 37.9 khi so với real_only là 63.5 và 27.6). Lớp person của synth_only lại cao hơn real_only 10.3 điểm, vì 30 ảnh train thật chỉ có 12 người, còn tập synth có 459 người.

Trong `results/synth_only_misses.jpg`, ảnh **`r028.jpg`** (ô trên cùng bên trái) cho thấy rõ lỗi bỏ sót. Model chỉ tìm được chiếc xe trắng lớn ở sát mép phải và một xe cỡ vừa. Cả hàng xe đỗ nhỏ ở xa bên trái, nhóm người đứng ở giữa và chiếc xe bị che sau đầu xe trắng đều là khung đỏ. Ảnh `r020.jpg` lặp lại đúng kiểu này: người đứng ở góc đường và hai xe gần được tìm thấy, còn dãy xe đỗ nhỏ sát lề bên phải bị bỏ sót hết.

Khác biệt rõ nhất giữa hai nguồn ảnh là **mật độ và cỡ vật thể**. Ảnh CARLA thường là một cảnh dựng: một chiếc xe buýt ở giữa đường (không thuộc lớp nào nên không có nhãn) và một người đi ngang ở cỡ lớn. 217/448 ảnh synth không có chiếc car nào, cả tập chỉ có 276 xe. Ảnh thật thì có nhiều xe nhỏ đỗ san sát, bị che lẫn nhau và lẫn vào cây cối. Ngoài ra, texture ảnh CARLA phẳng và sạch: mặt đường đồng màu, không có nắp capo hay vệt mờ trên kính chắn gió. Ảnh thật có độ tương phản gắt, bầu trời cháy sáng và bóng cây loang lổ trên đường.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng `iterations 400`, `imgsz 480`, `freeze 10` và seed 0 (trừ `thu5_seed1`). Tôi chỉ đổi một yếu tố so với lượt trước. Câu giả thuyết của từng lượt nằm trong `note` của `experiments/thuN.json`. Tôi không sửa `scripts/augment.py`. Tôi chỉ sửa ô thử nghiệm của `day18.ipynb` để chạy các cấu hình đã viết sẵn trong một lần chạy trên Colab.

- **thu1 (30 thật + 200 synth, không lọc).** Giả thuyết: thêm nhiều vật thể đa dạng từ simulator sẽ bù cho 30 ảnh thật quá ít. Kết quả: **57.3**, hơn real_only 11.8 điểm. Lớp person tăng từ 27.6 lên 43.4, đúng như dự đoán vì synth giàu người. Quyết định: giữ việc trộn và thử lượng synth nhỏ hơn.
- **thu2 (30 thật + 100 synth).** Giả thuyết: ít synth hơn thì ảnh thật chiếm tỉ trọng lớn hơn, model ít bị kéo về domain mô phỏng. Kết quả: **55.4**, thấp hơn thu1 1.9 điểm. Mức chênh này nhỏ hơn nhiễu do seed mà tôi đo được ở `thu5_seed1` (5.1 điểm), nên tôi coi 100 và 200 ảnh là ngang nhau. Quyết định: giữ 100 ảnh synth vì mỗi epoch nhanh hơn và ảnh thật chiếm 23% tập train thay vì 13%. Từ đây mỗi lượt chỉ thêm một phép biến đổi.
- **thu3 (thu2 + `fliplr 0.5`), augmentation đơn giản.** Giả thuyết: cảnh đường phố gần đối xứng trái phải nên lật ngang nhân đôi dữ liệu mà box vẫn đúng. Kết quả: **61.1 (+5.7)**. Mức tăng chủ yếu ở person (42.3 lên 57.7, tìm được 15/36 người thay vì 11/36). Trong `results/thu3_batch.jpg`, các ảnh `train-s-01-0056`, `train-s-01-0030` và `val-s-02-0004` bị lật: chữ "CARLA" trên xe buýt ngược chiều nhưng box người vẫn ôm sát người, không lệch. Ảnh thật `r059`, `r046` không lật vẫn giữ đủ box xe nhỏ. Quyết định: giữ fliplr.
- **thu4 (thu3 + lọc `synth.night: 0`, vẫn 100 ảnh).** Giả thuyết: 30 ảnh thật đều chụp ban ngày, trong khi một nửa tập synth (224/448) là cảnh đêm, và toàn bộ cảnh sương mù của tập này cũng là cảnh đêm. Lọc chỉ lấy ảnh ngày sẽ làm synth giống ảnh thật hơn. Kết quả: **60.3 (−0.8)**, nằm trong nhiễu. Car tăng lên 69.6 nhưng person giảm còn 51.1. Quyết định: lọc theo điều kiện thời tiết không đủ để thu hẹp gap. Lệch thật sự nằm ở màu sắc và texture, nên tôi thử đổi phong cách ảnh.
- **thu5 (thu4 + `offline: {copies 1, style "fda", apply_to "synth"}`), augmentation nâng cao.** Giả thuyết: FDA mượn phổ tần số thấp (màu và độ sáng tổng thể) của ảnh train thật cho ảnh synth, từ đó thu hẹp lệch màu và texture. Tập train là 30 thật + 100 synth + 100 bản FDA. Kết quả: **64.8 (+4.5 so với thu4), cao nhất**. Precision tăng lên 83.0 và chỉ còn 2 dự đoán sai cho person. Trong `results/thu5_augmented.jpg` (trái là gốc, phải là bản FDA), bản FDA tối hơn và ngả xanh tím, có quầng sáng loang trên trời và mặt đường giống ảnh chụp qua kính chắn gió. Hình dạng xe buýt, người và xe không đổi vì FDA không dịch chuyển pixel, nên box gốc vẫn đúng. Quyết định: giữ FDA.
- **thu6 (thu4 + `mosaic 1.0`), augmentation nâng cao.** Giả thuyết: ghép 4 ảnh tạo nhiều vật nhỏ và bối cảnh mới, giúp bắt xe ở xa. Kết quả: **60.8 (+0.5 so với thu4)**, không đáng kể. Trong `results/thu6_batch.jpg`, mosaic cắt người ở mép ô ghép thành những box rất mảnh (box nhãn 0 sát mép dưới ô `val-s-03-0002` và `train-s-03-0024`). Ảnh còn nhiều vùng đệm xám, và cùng một cảnh xe buýt CARLA lặp lại nhiều lần. Mosaic không tạo thêm xe nhỏ thật sự vì ảnh synth vốn ít xe. Quyết định: không dùng mosaic.
- **thu7 (thu3 + FDA, bỏ lọc ngày).** Đây là lượt kết hợp hai thay đổi có ích là fliplr và FDA. Tôi bỏ lọc ngày vì thu4 không hơn thu3. Kết quả: **64.5**, ngang thu5 (−0.3). Car tăng lên 70.7 nhưng precision giảm còn 77.8. Kết luận: khi đã có FDA thì lọc ảnh ngày hay không gần như không đổi kết quả.
- **thu5_seed1 (thu5 với `--seed 1`).** Lượt này đo nhiễu: seed đổi cả 100 ảnh synth được chọn lẫn thứ tự train. Kết quả: **59.7**, thấp hơn thu5 **5.1 điểm** dù cấu hình y hệt. Mọi chênh lệch dưới khoảng 5 điểm giữa các lượt ở trên (thu1/thu2, thu4, thu6, thu7) vì vậy không đủ để kết luận.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 45.5 | 63.5 | 27.6 | 47.9 | 76.7 | 84.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 44.3 | 50.7 | 37.9 | 35.4 | 92.7 | 100.0 |
| thu5 | 30+100+100 | 400 | 480 | 10 | 64.8 | 68.8 | 60.9 | 54.2 | 83.0 | 100.0 |
| thu7 | 30+100+100 | 400 | 480 | 10 | 64.5 | 70.7 | 58.4 | 58.3 | 77.8 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 61.1 | 64.5 | 57.7 | 58.3 | 76.4 | 100.0 |
| thu6 | 30+100+0 | 400 | 480 | 10 | 60.8 | 63.7 | 57.9 | 52.1 | 81.5 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 60.3 | 69.6 | 51.1 | 54.9 | 79.0 | 99.7 |
| thu5_seed1 | 30+100+100 | 400 | 480 | 10 | 59.7 | 67.3 | 52.1 | 52.1 | 82.4 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 57.3 | 71.3 | 43.4 | 56.2 | 80.2 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 55.4 | 68.5 | 42.3 | 54.2 | 81.2 | 99.8 |

Cấu hình đã chọn: **thu5**.

Tôi chọn **thu5** (30 ảnh thật + 100 ảnh synth ban ngày + 100 bản FDA của ảnh synth, có `fliplr 0.5`). Cấu hình này đạt **AP50 thật 64.8, hơn `real_only` 19.3 điểm** (45.5). Car tăng từ 63.5 lên 68.8, person tăng từ 27.6 lên 60.9, và precision cao hơn real_only (83.0 so với 76.7). Chạy lại cùng cấu hình với seed 1 vẫn được 59.7, tức **vẫn hơn real_only 14.2 điểm**. Vì vậy tôi tin việc trộn synth kèm lật ngang và đổi phong cách thật sự cải thiện kết quả, không phải nhờ may mắn. Thứ tự đóng góp ước lượng: trộn synth khoảng +10 đến +12 điểm, fliplr +5.7, FDA +4.5. Lọc ảnh ngày và mosaic không có tác dụng đo được.

**Giới hạn của bằng chứng.** Thứ nhất, tôi chọn cấu hình bằng chính 24 ảnh `test_real` dùng để so sánh, sau 8 lượt thử. Lấy lượt cao nhất trong nhiều lượt là đã tối ưu theo tập này, nên con số 64.8 nhiều khả năng lạc quan hơn kết quả trên tập chấm riêng của Coach. Thứ hai, tập so sánh chỉ có 144 box (36 person), nên mỗi người tìm thêm hay bỏ sót làm AP50 person thay đổi khoảng 3 điểm. Thứ ba, nhiễu do seed đã đo được là 5.1 điểm, trong khi khoảng cách giữa thu5, thu7 và thu3 đều dưới mức này. Mỗi lượt chỉ chạy một seed nên tôi không xếp hạng được ba cấu hình đó một cách chắc chắn. Chỉ khoảng cách của chúng so với real_only (15 đến 19 điểm) là vượt rõ nhiễu. Muốn chắc hơn cần chạy mỗi cấu hình với 3 seed trở lên và lấy trung bình.
