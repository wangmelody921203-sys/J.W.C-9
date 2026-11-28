# 🚀 快速開始指南 - 三項驗證系統

## ⚡ 5 分鐘快速上手

### 1️⃣ 準備工作（1 分鐘）

**確認文件已存在：**
```bash
✅ verification_home.html      # 驗證系統首頁
✅ speed_test.html             # 速度驗證
✅ cognition_test.html         # 認知準確性驗證
✅ privacy_test.html           # 隱私驗證
✅ sheets_integration.py       # Google Sheets 模組
✅ .env.example                # 環境變數配置範例
```

**設置 Google Sheets 認證：**
1. 從 Google Cloud Console 下載服務帳號 JSON 密鑰文件
2. 複製 `.env.example` 為 `.env`
3. 設置 `GOOGLE_SHEETS_CREDENTIALS` 為你的 JSON 文件路徑

**檢查依賴安裝：**
```bash
pip install -r requirements.txt
```

---

### 2️⃣ 啟動後端（1 分鐘）

**打開 PowerShell/Terminal 並執行：**
```bash
cd "C:\Users\Yun-Shao\OneDrive\桌面\凱文專題2026"
python api_server.py
```

**預期輸出：**
```
 * Running on http://127.0.0.1:5000
 * Press CTRL+C to quit
```

---

### 3️⃣ 打開驗證首頁（1 分鐘）

**在瀏覽器中打開：**
```
file:///C:/Users/Yun-Shao/OneDrive/桌面/凱文專題2026/verification_home.html
```

**或者在 VS Code 中：**
1. 右鍵點擊 `verification_home.html`
2. 選擇「用 Live Server 打開」
3. 或按 Alt+L + Alt+O

---

### 4️⃣ 開始測試（2 分鐘）

#### 🏃 速度驗證（約 1-2 分鐘）
1. 點擊首頁上的「⏱️ 速度驗證」卡片
2. 點擊「開始測試」按鈕
3. 允許相機訪問
4. 系統自動進行 33 次測量
5. 測試完成後點擊「📤 上傳到試算表」

#### 🧠 認知準確性驗證（3-5 分鐘）
1. 點擊首頁上的「🧠 認知準確性驗證」卡片
2. 點擊「📤 上傳圖片」
3. 選擇一張包含人臉的圖片
4. 系統自動識別情緒
5. 選擇「預期情緒」
6. 點擊「✅ 提交結果」
7. 重複上述步驟（需要 63 個案例以完成測試）
8. 點擊「📤 上傳到試算表」

#### 🔒 隱私驗證（約 30 秒）
1. 點擊首頁上的「🔒 隱私驗證」卡片
2. 頁面自動進行 4 項隱私檢查
3. 查看檢查結果
4. 點擊「📤 上傳到試算表」

---

## 📊 預期結果

### ✅ 成功指標

**速度驗證：**
- ✅ 能夠訪問相機
- ✅ 顯示 33 次測量
- ✅ 計算出平均響應時間
- ✅ 能夠上傳到 Google Sheets

**認知準確性驗證：**
- ✅ 能夠上傳圖片
- ✅ 系統能識別情緒
- ✅ 能計算準確度百分比
- ✅ 能夠上傳到 Google Sheets

**隱私驗證：**
- ✅ 顯示 4 項檢查都已通過
- ✅ 顯示檢查結果統計
- ✅ 能夠上傳到 Google Sheets

### 📍 試算表位置
- **URL：** https://docs.google.com/spreadsheets/d/1QWL3lkLLfw4m8lhPGaNQKVSqg9eBV5-W4xOnXsUI4z8
- **工作表：** 速度驗證、認知準確性驗證、隱私驗證

---

## 🐛 常見問題

### ❌ 問題：無法訪問相機
**解決方案：**
1. 檢查瀏覽器是否要求相機權限
2. 點擊「允許」授予權限
3. 如果還是不行，嘗試使用 Chrome/Firefox
4. 檢查防火牆設置

### ❌ 問題：上傳到試算表失敗
**解決方案：**
1. 確認後端正在運行（`python api_server.py`）
2. 檢查網路連接
3. 查看瀏覽器控制台是否有錯誤（F12 → Console）
4. 確認服務帳號有試算表的編輯權限

### ❌ 問題：無法識別情緒
**解決方案：**
1. 確保圖片中有清晰的人臉
2. 光線充足
3. 人臉不被遮擋
4. 嘗試不同的圖片

### ❌ 問題：Python 模組找不到
**解決方案：**
```bash
pip install google-auth google-auth-oauthlib google-auth-httplib2 google-api-python-client flask flask-cors
```

---

## 🔧 配置檢查

### 後端 URL
```
默認：http://127.0.0.1:5000
可在 URL 中修改：?api=http://your-server:port
```

### Google Sheets 試算表
```
試算表 ID：1QWL3lkLLfw4m8lhPGaNQKVSqg9eBV5-W4xOnXsUI4z8
服務帳號：emotionsense-api@fluted-depth-516116-m8.iam.gserviceaccount.com
```

---

## 📱 瀏覽器要求

| 功能 | 需求 |
|-----|------|
| 速度驗證 | 需要 WebRTC 和相機訪問 |
| 認知驗證 | 支持文件上傳 |
| 隱私驗證 | 標準 HTML5 |
| 試算表上傳 | 需要網路連接 |

**推薦瀏覽器：**
- ✅ Chrome 90+
- ✅ Firefox 88+
- ✅ Edge 90+
- ⚠️ Safari（某些功能可能不支持）

---

## 📞 技術支援

如遇到問題：

1. **查看瀏覽器控制台：** F12 → Console 標籤
2. **查看後端日誌：** 查看 Python 控制台輸出
3. **檢查網路：** F12 → Network 標籤 → 檢查 API 請求
4. **查看文檔：** `VERIFICATION_SYSTEM_GUIDE.md`

---

## ⏱️ 預估時間

| 任務 | 時間 |
|-----|------|
| 安裝依賴 | 2-3 分鐘 |
| 啟動後端 | 1 分鐘 |
| 打開首頁 | 30 秒 |
| 速度驗證 | 1-2 分鐘 |
| 認知驗證 | 3-5 分鐘（單個圖片） |
| 隱私驗證 | 30 秒 |
| 上傳到試算表 | 10-30 秒 |

**總計：** 8-15 分鐘（首次完整運行）

---

## 🎓 下一步

1. **完成所有測試** - 完成 33 個速度測試和 63 個認知測試
2. **查看試算表** - 在 Google Sheets 中查看收集的所有數據
3. **生成報告** - 匯出數據進行分析
4. **調整優化** - 根據結果優化系統

---

**祝測試順利！** 🚀

更新時間：2026-11-29 00:35 UTC+8
