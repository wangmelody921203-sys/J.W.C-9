#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
測試 Google Sheets API 整合
"""

import json
from datetime import datetime
from pathlib import Path

from sheets_integration import upload_speed_test_results


def test_google_sheets_integration():
    """測試 Google Sheets API 整合"""

    # 試算表配置
    SPREADSHEET_ID = "1QWL3lkLLfw4m8lhPGaNQKVSqg9eBV5-W4xOnXsUI4z8"
    SHEET_NAME = "速度驗證"

    # 模擬測試數據
    test_data = {
        "timestamp": datetime.now().isoformat(),
        "device_type": "筆記型電腦",
        "remarks": "測試環境：光線充足、距離30cm",
        "results": [
            {"時間ms": 123, "情緒結果": "Happy", "準確度": "95.2%"},
            {"時間ms": 145, "情緒結果": "Neutral", "準確度": "87.3%"},
            {"時間ms": 112, "情緒結果": "Sad", "準確度": "91.5%"},
            {"時間ms": 135, "情緒結果": "Angry", "準確度": "88.9%"},
            {"時間ms": 128, "情緒結果": "Surprise", "準確度": "92.1%"},
        ],
    }

    print("[TEST] Starting Google Sheets API integration test...")
    print(f"[CONFIG] Spreadsheet ID: {SPREADSHEET_ID}")
    print(f"[CONFIG] Sheet Name: {SHEET_NAME}")
    print(f"[DATA] Test payload: {json.dumps(test_data, ensure_ascii=False, indent=2)}")

    # 上傳到 Google Sheets
    result = upload_speed_test_results(SPREADSHEET_ID, SHEET_NAME, test_data)

    print("\n[RESULT] Upload result:")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if result.get("success"):
        print("\n[SUCCESS] Data uploaded to Google Sheets successfully!")
    else:
        print(f"\n[ERROR] Upload failed: {result.get('message')}")

    return result


if __name__ == "__main__":
    test_google_sheets_integration()
