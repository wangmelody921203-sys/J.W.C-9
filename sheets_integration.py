"""
Google Sheets API 整合模組
用於將測試結果上傳到 Google Sheets
"""

import json
import os
from pathlib import Path
from typing import Optional

from google.auth.transport.requests import Request
from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


class GoogleSheetsAPI:
    """Google Sheets API 管理類"""

    SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

    def __init__(self, credentials_json_path: str | Path | None = None):
        """
        初始化 Google Sheets API 客戶端

        Args:
            credentials_json_path: 服務帳號 JSON 文件路徑。
                                  如果為 None，嘗試從環境變數 GOOGLE_SHEETS_CREDENTIALS_B64 (base64)
                                  或 GOOGLE_SHEETS_CREDENTIALS (JSON 文件路徑) 讀取。
        """
        self.service = None
        self.credentials = None

        if credentials_json_path is None:
            # 優先嘗試 base64 編碼的環境變數
            credentials_b64 = os.environ.get("GOOGLE_SHEETS_CREDENTIALS_B64")
            if credentials_b64:
                self._initialize_service_from_base64(credentials_b64)
                return
            
            # 再嘗試 JSON 文件路徑環境變數
            credentials_json_path = os.environ.get("GOOGLE_SHEETS_CREDENTIALS")

        if credentials_json_path is None:
            # 嘗試使用本地預設路徑
            credentials_json_path = Path("fluted-depth-516116-m8-cb4102b8323d.json")

        if credentials_json_path is None or not Path(credentials_json_path).exists():
            raise FileNotFoundError(
                f"Google Sheets 認證文件不存在：{credentials_json_path}。"
                "請提供 JSON 文件路徑或設置 GOOGLE_SHEETS_CREDENTIALS_B64 環境變數。"
            )

        self._initialize_service(str(credentials_json_path))

    def _initialize_service(self, credentials_path: str) -> None:
        """初始化 Google Sheets 服務"""
        try:
            self.credentials = Credentials.from_service_account_file(
                credentials_path, scopes=self.SCOPES
            )
            self.service = build("sheets", "v4", credentials=self.credentials)
        except Exception as e:
            raise RuntimeError(f"初始化 Google Sheets API 失敗：{e}")

    def _initialize_service_from_base64(self, credentials_b64: str) -> None:
        """從 base64 編碼的 JSON 初始化 Google Sheets 服務"""
        import base64
        try:
            # Decode base64
            credentials_json_str = base64.b64decode(credentials_b64).decode('utf-8')
            credentials_dict = json.loads(credentials_json_str)
            
            # Create credentials from dictionary
            self.credentials = Credentials.from_service_account_info(
                credentials_dict, scopes=self.SCOPES
            )
            self.service = build("sheets", "v4", credentials=self.credentials)
        except Exception as e:
            raise RuntimeError(f"從 base64 環境變數初始化 Google Sheets API 失敗：{e}")

    def append_rows(
        self,
        spreadsheet_id: str,
        sheet_name: str,
        values: list[list],
        value_input_option: str = "USER_ENTERED",
    ) -> dict:
        """
        將行追加到試算表

        Args:
            spreadsheet_id: 試算表 ID
            sheet_name: 工作表名稱（例如 "速度驗證"）
            values: 要追加的行列表
            value_input_option: 值輸入選項（"RAW" 或 "USER_ENTERED"）

        Returns:
            API 回應字典
        """
        try:
            body = {"values": values}
            result = (
                self.service.spreadsheets()
                .values()
                .append(
                    spreadsheetId=spreadsheet_id,
                    range=sheet_name,
                    valueInputOption=value_input_option,
                    body=body,
                )
                .execute()
            )
            return result
        except HttpError as e:
            raise RuntimeError(f"追加行到試算表失敗：{e}")

    def update_cells(
        self,
        spreadsheet_id: str,
        sheet_name: str,
        range_notation: str,
        values: list[list],
        value_input_option: str = "USER_ENTERED",
    ) -> dict:
        """
        更新試算表中的特定範圍

        Args:
            spreadsheet_id: 試算表 ID
            sheet_name: 工作表名稱
            range_notation: 範圍標記法（例如 "A1:D10"）
            values: 要寫入的值
            value_input_option: 值輸入選項

        Returns:
            API 回應字典
        """
        try:
            body = {"values": values}
            result = (
                self.service.spreadsheets()
                .values()
                .update(
                    spreadsheetId=spreadsheet_id,
                    range=f"{sheet_name}!{range_notation}",
                    valueInputOption=value_input_option,
                    body=body,
                )
                .execute()
            )
            return result
        except HttpError as e:
            raise RuntimeError(f"更新試算表失敗：{e}")

    def get_values(
        self,
        spreadsheet_id: str,
        sheet_name: str,
        range_notation: str = "A1:Z1000",
    ) -> list[list]:
        """
        讀取試算表中的值

        Args:
            spreadsheet_id: 試算表 ID
            sheet_name: 工作表名稱
            range_notation: 範圍標記法

        Returns:
            試算表中的值
        """
        try:
            result = (
                self.service.spreadsheets()
                .values()
                .get(spreadsheetId=spreadsheet_id, range=f"{sheet_name}!{range_notation}")
                .execute()
            )
            return result.get("values", [])
        except HttpError as e:
            raise RuntimeError(f"讀取試算表失敗：{e}")

    def clear_range(
        self,
        spreadsheet_id: str,
        sheet_name: str,
        range_notation: str = "A1:Z1000",
    ) -> dict:
        """
        清除試算表中的範圍

        Args:
            spreadsheet_id: 試算表 ID
            sheet_name: 工作表名稱
            range_notation: 範圍標記法

        Returns:
            API 回應字典
        """
        try:
            result = (
                self.service.spreadsheets()
                .values()
                .clear(
                    spreadsheetId=spreadsheet_id,
                    range=f"{sheet_name}!{range_notation}",
                )
                .execute()
            )
            return result
        except HttpError as e:
            raise RuntimeError(f"清除試算表範圍失敗：{e}")


def upload_speed_test_results(
    spreadsheet_id: str,
    sheet_name: str,
    test_data: dict,
    credentials_path: Optional[str | Path] = None,
) -> dict:
    """
    上傳速度測試結果到 Google Sheets

    Args:
        spreadsheet_id: 試算表 ID
        sheet_name: 工作表名稱
        test_data: 包含測試結果的字典
            - timestamp: ISO 格式的時間戳
            - device_type: 設備類型
            - remarks: 測試備註
            - results: 包含測試結果的列表（每個項目有 時間ms、情緒結果、準確度）
        credentials_path: 認證文件路徑

    Returns:
        上傳結果字典
    """
    try:
        sheets_api = GoogleSheetsAPI(credentials_path)

        # 準備要上傳的數據 - 只上傳實際的測試結果行
        rows = []

        # 添加測試結果
        for i, result in enumerate(test_data.get("results", []), 1):
            rows.append(
                [
                    str(i),
                    test_data.get("timestamp", ""),  # 測試時間
                    test_data.get("device_type", ""),  # 設備類型 (or test item)
                    test_data.get("remarks", ""),  # 備註
                    str(result.get("時間ms", "")),  # 時間(ms)
                    result.get("情緒結果", ""),  # 情緒結果
                    result.get("準確度", ""),  # 準確度
                ]
            )

        # 上傳到試算表
        response = sheets_api.append_rows(spreadsheet_id, sheet_name, rows)

        return {
            "success": True,
            "message": f"成功上傳 {len(test_data.get('results', []))} 筆測試結果",
            "response": response,
        }
    except Exception as e:
        return {
            "success": False,
            "message": str(e),
            "error": str(e),
        }


def upload_cognition_test_results(
    spreadsheet_id: str,
    sheet_name: str,
    test_data: dict,
    credentials_path: Optional[str | Path] = None,
) -> dict:
    """
    上傳認知準確性驗證結果到 Google Sheets

    Args:
        spreadsheet_id: 試算表 ID
        sheet_name: 工作表名稱
        test_data: 包含測試結果的字典
            - timestamp: ISO 格式的時間戳
            - results: 包含測試結果的列表（每個項目有 序號、預期情緒、識別結果、置信度、結果）
        credentials_path: 認證文件路徑

    Returns:
        上傳結果字典
    """
    try:
        sheets_api = GoogleSheetsAPI(credentials_path)

        rows = []

        # 添加測試結果 - 認知測試有不同的列結構
        for result in test_data.get("results", []):
            rows.append(
                [
                    str(result.get("序號", "")),
                    test_data.get("timestamp", ""),  # 測試時間
                    result.get("預期情緒", ""),  # 測試項目
                    str(result.get("置信度", "")),  # 時間(ms) - 用置信度替代
                    result.get("識別結果", ""),  # 情緒結果
                    result.get("結果", ""),  # 準確度
                    "",  # 備註
                ]
            )

        response = sheets_api.append_rows(spreadsheet_id, sheet_name, rows)

        return {
            "success": True,
            "message": f"成功上傳 {len(test_data.get('results', []))} 筆認知驗證結果",
            "response": response,
        }
    except Exception as e:
        return {
            "success": False,
            "message": str(e),
            "error": str(e),
        }


def upload_privacy_test_results(
    spreadsheet_id: str,
    sheet_name: str,
    test_data: dict,
    credentials_path: Optional[str | Path] = None,
) -> dict:
    """
    上傳隱私驗證結果到 Google Sheets

    Args:
        spreadsheet_id: 試算表 ID
        sheet_name: 工作表名稱
        test_data: 包含測試結果的字典
            - timestamp: ISO 格式的時間戳
            - results: 包含測試結果的列表（每個項目有 id、title、passed）
        credentials_path: 認證文件路徑

    Returns:
        上傳結果字典
    """
    try:
        sheets_api = GoogleSheetsAPI(credentials_path)

        rows = []

        # 添加測試結果 - 隱私測試有不同的列結構
        for i, result in enumerate(test_data.get("results", []), 1):
            rows.append(
                [
                    str(i),
                    test_data.get("timestamp", ""),  # 測試時間
                    result.get("title", ""),  # 檢查項目
                    "通過" if result.get("passed", False) else "失敗",  # 檢查結果
                    result.get("id", ""),  # 詳細信息
                ]
            )

        response = sheets_api.append_rows(spreadsheet_id, sheet_name, rows)

        return {
            "success": True,
            "message": f"成功上傳 {len(test_data.get('results', []))} 筆隱私驗證結果",
            "response": response,
        }
    except Exception as e:
        return {
            "success": False,
            "message": str(e),
            "error": str(e),
        }


if __name__ == "__main__":
    # 測試用例
    test_spreadsheet_id = "1QWL3lkLLfw4m8lhPGaNQKVSqg9eBV5-W4xOnXsUI4z8"
    test_sheet_name = "速度驗證"

    test_data = {
        "timestamp": "2026-11-29T00:00:00",
        "device_type": "筆記型電腦",
        "remarks": "測試環境：光線充足",
        "results": [
            {"時間ms": 123, "情緒結果": "Happy", "準確度": "95.2%"},
            {"時間ms": 145, "情緒結果": "Neutral", "準確度": "87.3%"},
        ],
    }

    result = upload_speed_test_results(test_spreadsheet_id, test_sheet_name, test_data)
    print(json.dumps(result, ensure_ascii=False, indent=2))
