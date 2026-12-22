import 'dart:typed_data';

String hexEncode(List<int> bytes) {
  final buffer = StringBuffer();
  for (final byte in bytes) {
    buffer.write(byte.toRadixString(16).padLeft(2, '0'));
  }
  return buffer.toString();
}

Uint8List hexDecode(String hex) {
  final normalized = hex.trim();
  if (normalized.length.isOdd) {
    throw FormatException('Hex string must have even length');
  }
  final out = Uint8List(normalized.length ~/ 2);
  for (var i = 0; i < out.length; i++) {
    final byte = int.tryParse(normalized.substring(i * 2, i * 2 + 2), radix: 16);
    if (byte == null) {
      throw FormatException('Invalid hex string');
    }
    out[i] = byte;
  }
  return out;
}

bool isSha256Hex(String value) {
  if (value.length != 64) return false;
  for (final code in value.codeUnits) {
    final isDigit = code >= 48 && code <= 57;
    final isLower = code >= 97 && code <= 102;
    final isUpper = code >= 65 && code <= 70;
    if (!isDigit && !isLower && !isUpper) return false;
  }
  return true;
}
