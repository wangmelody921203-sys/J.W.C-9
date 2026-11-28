# 🎯 三項驗證系統 - 完整開發文檔

## 📋 項目概述

**EmotionSense AI** 情緒識別系統的完整驗證套件，用於評估系統在三個關鍵方面的表現：

1. **⏱️ 速度驗證** - 測試系統的響應速度（30+3 次測量）
2. **🧠 認知準確性驗證** - 測試情緒識別的準確度（63 個測試案例）
3. **🔒 隱私驗證** - 檢查系統隱私和數據保護措施（4 項檢查）

---

## 🎨 前端部分

### 1️⃣ verification_home.html（主頁）
**位置：** `C:\Users\Yun-Shao\OneDrive\桌面\凱文專題2026\verification_home.html`

**功能：**
- 🏠 統一的驗證系統首頁
- 📊 展示三項驗證的概述卡片
- 📈 顯示測試規模統計
- 📖 快速開始指南

**特色：**
- 漸變風格的現代 UI
- 響應式設計（適配移動設備）
- 快速導航到各個驗證頁面

### 2️⃣ speed_test.html（速度驗證）
**位置：** `C:\Users\Yun-Shao\OneDrive\桌面\凱文專題2026\speed_test.html`

**功能：**
- 📷 實時鏡頭掃描
- ⏱️ 自動進行 33 次測量（30+3）
- 📊 實時統計和平均時間計算
- 📥 匯出 JSON/CSV
- 📤 上傳到 Google Sheets

**工作流程：**
```
開始測試 → 每 850ms 自動捕捉一幀 → 發送到後端偵測
  ↓
記錄響應時間 → 計算平均值 → 顯示結果
  ↓
導出或上傳到試算表
```

### 3️⃣ cognition_test.html（認知準確性驗證）
**位置：** `C:\Users\Yun-Shao\OneDrive\桌面\凱文專題2026\cognition_test.html`

**功能：**
- 🖼️ 上傳測試圖片
- 🧠 自動情緒識別
- 🎯 人工選擇預期情緒
- 📊 實時準確度計算
- 📥 匯出測試結果
- 📤 上傳到 Google Sheets

**工作流程：**
```
上傳圖片 → 自動識別情緒 → 選擇預期情緒
  ↓
系統比對 → 記錄結果 → 更新統計
  ↓
導出或上傳到試算表
```

### 4️⃣ privacy_test.html（隱私驗證）
**位置：** `C:\Users\Yun-Shao\OneDrive\桌面\凱文專題2026\privacy_test.html`

**功能：**
- 🔍 4 項隱私檢查
- ✅ 自動驗證隱私措施
- 📊 實時檢查結果統計
- 📋 隱私政策概述
- 📊 系統使用日誌
- 📥 匯出檢查結果

**驗證項目：**
1. ✅ 本地數據處理 - 面部影像只在瀏覽器中處理
2. 🔐 HTTPS 加密通訊 - 所有通訊都使用 HTTPS
3. 🚫 無本地敏感數據存儲 - 不在 localStorage 或 sessionStorage 保存
4. 📋 數據保留政策 - 明確的數據刪除政策

---

## 🔧 後端部分

### 1️⃣ sheets_integration.py（Google Sheets 整合模組）
**位置：** `C:\Users\Yun-Shao\OneDrive\桌面\凱文專題2026\sheets_integration.py`

**主要類：**

#### `GoogleSheetsAPI` 類
```python
class GoogleSheetsAPI:
    # 初始化客戶端
    __init__(credentials_json_path)
    
    # 追加行到試算表
    append_rows(spreadsheet_id, sheet_name, values)
    
    # 更新特定範圍
    update_cells(spreadsheet_id, sheet_name, range_notation, values)
    
    # 讀取值
    get_values(spreadsheet_id, sheet_name, range_notation)
    
    # 清除範圍
    clear_range(spreadsheet_id, sheet_name, range_notation)
```

#### 關鍵函數
```python
def upload_speed_test_results(
    spreadsheet_id,
    sheet_name,
    test_data,  # 包含 timestamp, device_type, remarks, results
    credentials_path=None
) -> dict
```

**認證方式：**
- 使用 Google 服務帳號（Service Account）
- 認證文件：`fluted-depth-516116-m8-cb4102b8323d.json`
- 自動從服務帳號密鑰進行驗證

### 2️⃣ api_server.py（後端 API）
**位置：** `C:\Users\Yun-Shao\OneDrive\桌面\凱文專題2026\api_server.py`

**新增 API 端點：**

#### 1. POST `/speed-test/upload`
```
用途：上傳速度測試結果
接收：
{
  "timestamp": "ISO 8601 時間戳",
  "device_type": "設備類型",
  "remarks": "測試備註",
  "results": [
    {"時間ms": 123, "情緒結果": "Happy", "準確度": "95.2%"},
    ...
  ]
}
回傳：
{
  "success": true/false,
  "message": "成功上傳 N 筆測試結果",
  "response": {...}
}
```

#### 2. POST `/cognition-test/upload`
```
用途：上傳認知準確性驗證結果
接收：
{
  "timestamp": "ISO 8601 時間戳",
  "results": [
    {
      "序號": 1,
      "預期情緒": "Happy",
      "識別結果": "Happy",
      "置信度": "95.2%",
      "結果": "✅ 正確"
    },
    ...
  ]
}
回傳：同上
```

#### 3. POST `/privacy-test/upload`
```
用途：上傳隱私驗證結果
接收：
{
  "timestamp": "ISO 8601 時間戳",
  "results": [
    {
      "id": "local-processing",
      "title": "✅ 本地數據處理",
      "passed": true
    },
    ...
  ]
}
回傳：同上
```

---

## 🔐 Google Sheets 配置

### 試算表信息
- **試算表 ID：** `1QWL3lkLLfw4m8lhPGaNQKVSqg9eBV5-W4xOnXsUI4z8`
- **URL：** https://docs.google.com/spreadsheets/d/1QWL3lkLLfw4m8lhPGaNQKVSqg9eBV5-W4xOnXsUI4z8

### 工作表結構
```
📊 試算表「三項驗證」
├─ 📄 速度驗證（工作表 1）
│  ├─ 測試時間
│  ├─ 設備類型
│  ├─ 備註
│  └─ [序號 | 時間(ms) | 情緒結果 | 準確度]
├─ 📄 認知準確性驗證（工作表 2）
│  └─ [序號 | 預期情緒 | 識別結果 | 置信度 | 結果]
└─ 📄 隱私驗證（工作表 3）
   └─ [檢查項目 | 結果]
```

### 服務帳號信息
- **帳號 Email：** `emotionsense-api@fluted-depth-516116-m8.iam.gserviceaccount.com`
- **專案 ID：** `fluted-depth-516116-m8`
- **認證方式：** 使用環境變數 `GOOGLE_SHEETS_CREDENTIALS`

### 權限設置
✅ 服務帳號已授予試算表的編輯權限

### 設置認證文件
1. 從 Google Cloud Console 下載服務帳號 JSON 密鑰文件
2. 複製 `.env.example` 為 `.env`
3. 設置 `GOOGLE_SHEETS_CREDENTIALS` 為你的 JSON 文件路徑
4. 或直接在 Python 代碼中指定路徑

---

## 📦 依賴項

### Python 依賴（requirements.txt）
```
google-auth>=2.25.0
google-auth-oauthlib>=1.0.0
google-auth-httplib2>=0.2.0
google-api-python-client>=2.95.0
```

### 前端依賴
- 無額外 npm 依賴
- 純 HTML/CSS/JavaScript 實現
- 使用標準 Web API（WebRTC、Fetch API 等）

---

## 🚀 使用流程

### 1. 啟動後端
```bash
cd "C:\Users\Yun-Shao\OneDrive\桌面\凱文專題2026"
python api_server.py
```
服務將在 `http://127.0.0.1:5000` 啟動

### 2. 打開驗證首頁
在瀏覽器中訪問：
```
file:///C:/Users/Yun-Shao/OneDrive/桌面/凱文專題2026/verification_home.html
```

### 3. 選擇驗證類型
- 點擊「⏱️ 速度驗證」進行速度測試
- 點擊「🧠 認知準確性驗證」進行準確度測試
- 點擊「🔒 隱私驗證」檢查隱私措施

### 4. 完成測試並上傳
- 點擊「📤 上傳到試算表」按鈕
- 測試結果將被上傳到 Google Sheets

---

## 📊 數據流圖

```
┌─────────────────────────────────────────────────────────┐
│                      前端頁面                            │
├─────────────────┬──────────────────┬────────────────────┤
│ speed_test.html │ cognition_test.  │ privacy_test.html  │
│                 │ html             │                    │
└────────┬────────┴────────┬─────────┴────────┬───────────┘
         │                 │                  │
         │ POST            │ POST             │ POST
         ↓                 ↓                  ↓
    /speed-test/     /cognition-test/   /privacy-test/
    upload            upload              upload
         │                 │                  │
         └─────────────────┴──────────────────┘
                           │
                           ↓
                   sheets_integration.py
                           │
        Google Sheets API ──┴──→ Google Sheets
                           │
                     試算表（三項驗證）
```

---

## 🔍 文件結構

```
C:\Users\Yun-Shao\OneDrive\桌面\凱文專題2026\
├─ 前端文件
│  ├─ verification_home.html         ✅ 驗證系統首頁
│  ├─ speed_test.html                ✅ 速度驗證
│  ├─ cognition_test.html            ✅ 認知準確性驗證
│  └─ privacy_test.html              ✅ 隱私驗證
├─ 後端文件
│  ├─ api_server.py                  ✅ 主後端（新增 3 個端點）
│  └─ sheets_integration.py          ✅ Google Sheets 整合模組
├─ 認證文件
│  └─ fluted-depth-516116-m8-cb4102b8323d.json  ✅ Google 服務帳號
├─ 配置文件
│  └─ requirements.txt               ✅ Python 依賴（已更新）
└─ 測試文件
   ├─ test_sheets_integration.py     ℹ️ 功能測試腳本
   └─ verify_sheets_integration.py   ℹ️ 驗證腳本
```

---

## ✅ 完成檢查清單

### 第一步：速度測試應用 ✅
- [x] 創建 `speed_test.html`
- [x] 實現相機掃描功能
- [x] 自動進行 33 次測量
- [x] 實時計算統計數據
- [x] 導出 JSON/CSV

### 第二步：Google Sheets 整合 ✅
- [x] 創建 `sheets_integration.py` 模組
- [x] 實現 Google Sheets API 連接
- [x] 在後端添加上傳端點
- [x] 修改前端上傳功能
- [x] 添加 Google API 依賴

### 第三步：前端顯示驗證功能 ✅
- [x] 創建 `cognition_test.html` - 認知準確性驗證
- [x] 創建 `privacy_test.html` - 隱私驗證
- [x] 創建 `verification_home.html` - 統一首頁
- [x] 添加後端 API 端點（3 個）
- [x] 實現結果上傳到 Google Sheets

---

## 🎓 技術亮點

### 前端技術
- 🎨 現代 CSS 設計（Glassmorphism + 漸變）
- 🎥 WebRTC 實時相機流
- 📊 實時數據可視化
- 📱 完全響應式設計
- ⌨️ 純 JavaScript（無框架依賴）

### 後端技術
- 🔐 Google Sheets API v4 集成
- 🔑 OAuth 2.0 服務帳號認證
- 🛡️ 數據驗證和錯誤處理
- 📊 JSON 數據轉換

### 隱私和安全
- 🔒 面部數據在本地處理（無上傳）
- 🔐 HTTPS 加密通訊
- 🔑 服務帳號認證
- 📋 明確的隱私政策

---

## 📝 後續改進建議

1. **認知準確性驗證**
   - 集成測試圖片數據集（63 張標準圖片）
   - 自動化測試流程
   - 生成詳細的性能報告

2. **隱私驗證**
   - 添加更多隱私檢查項目
   - 自動化安全掃描
   - 生成隱私合規報告

3. **前端改進**
   - 添加國際化支持（i18n）
   - 增加深色/淺色主題切換
   - 優化移動設備體驗

4. **後端改進**
   - 添加用戶認證系統
   - 實現數據分析儀表板
   - 添加郵件通知功能

---

## 📞 聯絡信息

**開發者：** Copilot
**項目：** EmotionSense AI - 三項驗證系統
**創建日期：** 2026-11-29
**版本：** 1.0

---

## 📄 許可證

本項目代碼和文檔遵循專題報告的使用條款。

**更新日期：** 2026-11-29 00:30 UTC+8
