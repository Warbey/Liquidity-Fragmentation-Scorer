import opengradient as og

EMAIL = "ernestamachree4@gmail.com"
PASSWORD = "your_model_hub_password_here"

model_name = "Stunnerr101/liquidity-fragmentation-scorer"

hub = og.ModelHub(email=EMAIL, password=PASSWORD)

try:
    hub.create_model(model_name, model_desc="Liquidity fragmentation scorer for DEX optimization")
    print("✅ Repository created (or already exists).")
except Exception as e:
    print("Repository note:", str(e))

hub.upload(model_path="liquidity_fragmentation_scorer.onnx", 
           model_name=model_name, 
           version="1.0.0")

print("🎉 Liquidity fragmentation scorer uploaded!")
print("Check https://hub.opengradient.ai/")
