// Exports ONE code-signing identity (certificate and private key) from the keychain as a
// password-protected .p12. Used by install-ci-secrets.sh; `security export` can only export
// every identity at once.
//
//   swift export-identity.swift <certificate SHA-1, hex> <output.p12>     (password on stdin)
//
// macOS asks for the login keychain password before it hands out the private key. That
// prompt is the consent step: this script cannot answer or skip it.

import CryptoKit
import Foundation
import Security

func fail(_ message: String) -> Never {
  FileHandle.standardError.write(Data("export-identity: \(message)\n".utf8))
  exit(1)
}

let arguments = CommandLine.arguments
guard arguments.count == 3 else { fail("usage: export-identity.swift <certificate SHA-1> <output.p12>") }
let wanted = arguments[1].lowercased()
let output = arguments[2]
guard let password = readLine(strippingNewline: true), !password.isEmpty else { fail("no password on stdin") }

let query: [String: Any] = [
  kSecClass as String: kSecClassIdentity,
  kSecMatchLimit as String: kSecMatchLimitAll,
  kSecReturnRef as String: true,
]
var found: CFTypeRef?
guard SecItemCopyMatching(query as CFDictionary, &found) == errSecSuccess, let identities = found as? [SecIdentity] else {
  fail("the keychain holds no signing identity")
}

let matches = identities.filter { identity in
  var certificate: SecCertificate?
  guard SecIdentityCopyCertificate(identity, &certificate) == errSecSuccess, let certificate else { return false }
  let digest = Insecure.SHA1.hash(data: SecCertificateCopyData(certificate) as Data)
  return digest.map { String(format: "%02x", $0) }.joined() == wanted
}
guard let identity = matches.first else { fail("no identity with certificate SHA-1 \(wanted)") }

var parameters = SecItemImportExportKeyParameters()
parameters.version = UInt32(SEC_KEY_IMPORT_EXPORT_PARAMS_VERSION)
parameters.passphrase = Unmanaged.passRetained(password as CFString)
var exported: CFData?
let status = SecItemExport(identity, .formatPKCS12, [], &parameters, &exported)
parameters.passphrase?.release()
guard status == errSecSuccess, let exported else {
  let reason = SecCopyErrorMessageString(status, nil) as String? ?? "error \(status)"
  fail("the identity was not exported (\(reason)). Was the keychain prompt declined?")
}

guard FileManager.default.createFile(atPath: output, contents: exported as Data, attributes: [.posixPermissions: 0o600]) else {
  fail("cannot write \(output)")
}
