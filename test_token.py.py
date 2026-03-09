# test_token.py.py - 测试Hugging Face API令牌
import os
from huggingface_hub import InferenceClient

print("=== 开始测试 Hugging Face API 令牌 ===\n")

# 1. 检查令牌是否已正确加载到环境变量中
token = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
if token:
    # 只显示令牌的前后几位，保护密钥安全
    print(f"✅ 令牌读取成功！")
    print(f"   令牌（部分）: hf_...{token[-8:]}")
else:
    print("❌ 未找到环境变量 HUGGINGFACEHUB_API_TOKEN！")
    print("   请确保已在当前终端窗口执行了 'set HUGGINGFACEHUB_API_TOKEN=你的令牌'")
    exit()

# 2. 尝试创建一个推理客户端（测试连接）
print("\n2. 正在测试与Hugging Face API的连接...")
try:
    # 使用一个轻量级、公开的模型进行测试
    client = InferenceClient(model="google/flan-t5-small", token=token)
    
    # 发送一个非常简单的测试请求
    test_response = client.text_generation("Hello, are you causal? Answer in one word:", max_new_tokens=3)
    
    print(f"✅ 连接与API调用成功！")
    print(f"   测试回复: '{test_response.strip()}'")
    print("\n🎉 恭喜！您的API密钥设置完全正确，可以运行主项目了。")
    
except Exception as e:
    print(f"❌ 连接或API调用失败！")
    print(f"   错误信息: {e}")
    print(f"\n💡 可能的原因：")
    print(f"   - 令牌无效或已过期")
    print(f"   - 网络连接问题")
    print(f"   - 模型暂时不可用")