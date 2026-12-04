## AgriScan
- All backend calls go through src/lib/agriscan-api.ts, which normalizes varied FastAPI response shapes into typed DTOs — so UI never depends on raw field names.
- Backend URL comes from VITE_API_BASE_URL (default http://localhost:8000), called directly from the browser; the FastAPI backend must allow CORS from the app origin.
- UI strings live in src/lib/i18n.ts (en/te/hi); add every new string to all three.
