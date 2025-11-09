import os
os.environ["TORCH_USE_CUDA_DSA"] = "1"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import pdf_reading_endpoint  # Assuming pdf_mining.py is in the app/routers directory

app = FastAPI()

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Include the router
app.include_router(pdf_reading_endpoint.router, prefix="/api/pdf", tags=["pdf_mining"])

@app.get("/")
async def root():
    return {"message": "Welcome to the RFP Analysis API"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, timeout_keep_alive=10000)