"""Demo district and sector lists shared by USSD, voice and the dashboard.

Kept in a tiny module without importing `.env`/config so the Streamlit
dashboard can use the same lists without loading backend secrets.
"""

from __future__ import annotations

DISTRICTS = {"1": "Gasabo", "2": "Kicukiro", "3": "Nyarugenge"}
SECTORS = {"1": "Kacyiru", "2": "Remera", "3": "Kimihurura"}

DISTRICT_NAMES = list(DISTRICTS.values())
SECTOR_NAMES = list(SECTORS.values())
