import ssl
import socket
import subprocess

def test_tls_handshake(server, port=443):
    print(f"\n[+] Testing PQC handshake with {server}:{port}\n")

    # Path to your oqs-openssl build of openssl
    openssl_path = "/usr/local/oqs/bin/openssl"  # Adjust if different

    cmd = [
        openssl_path, "s_client",
        "-connect", f"{server}:{port}",
        "-groups", "X25519+MLKEM768",  # Hybrid PQC group
        "-tls1_3"
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        output = result.stdout

        # Check if hybrid group was accepted
        if "Key Share" in output:
            print("[✓] Key Share Extension Found")
            if "x25519_mlkem768" in output.lower():
                print("[✓] Server supports X25519+ML-KEM-768 hybrid key exchange!")
            else:
                print("[!] Key share doesn't mention X25519+ML-KEM-768. Might be unsupported.")
        else:
            print("[!] TLS handshake failed or no Key Share info found.")
        print("\n--- Handshake Output ---\n")
        print(output.split("Server Temp Key")[0])  # Truncated output
    except subprocess.TimeoutExpired:
        print("[!] Handshake timed out.")
    except Exception as e:
        print(f"[!] Error: {e}")

if __name__ == "__main__":
    target_host = "pq.cloudflareresearch.com"  # Example PQC server
    test_tls_handshake(target_host)
