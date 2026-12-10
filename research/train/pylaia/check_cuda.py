import torch

print("PyTorch:", torch.__version__)
print("CUDA disponível:", torch.cuda.is_available())
print("Versão CUDA:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPUs:", torch.cuda.device_count())

    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    try:
        device = torch.device("cuda:0")
        a = torch.randn(1000, 1000, device=device)
        b = torch.randn(1000, 1000, device=device)
        c = torch.matmul(a, b)
        torch.cuda.synchronize()

        print("Teste de cálculo GPU: OK")
        print("Resultado:", c.shape)

    except Exception as e:
        print("ERRO no cálculo GPU:")
        print(e)
else:
    print("CUDA não está disponível.")
