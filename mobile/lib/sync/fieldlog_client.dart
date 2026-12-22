import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;

import '../models/entry_manifest.dart';
import '../models/log_event.dart';

class NodeInfo {
  NodeInfo({
    required this.nodeId,
    required this.version,
    required this.entriesCount,
    required this.totalBytes,
    this.dataDir,
  });

  final String nodeId;
  final String version;
  final int entriesCount;
  final int totalBytes;
  final String? dataDir;

  factory NodeInfo.fromJson(Map<String, dynamic> json) {
    return NodeInfo(
      nodeId: json['node_id'] as String? ?? '',
      version: json['version'] as String? ?? '',
      entriesCount: (json['entries_count'] as num?)?.toInt() ?? 0,
      totalBytes: (json['total_bytes'] as num?)?.toInt() ?? 0,
      dataDir: json['data_dir'] as String?,
    );
  }
}

class FieldLogApiException implements Exception {
  FieldLogApiException(this.statusCode, this.message);
  final int statusCode;
  final String message;

  @override
  String toString() => 'FieldLogApiException($statusCode): $message';
}

/// HTTP client for a paired fieldlog-node.
class FieldLogClient {
  FieldLogClient({
    required this.baseUrl,
    this.token = '',
    http.Client? httpClient,
  }) : _http = httpClient ?? http.Client();

  final String baseUrl;
  final String token;
  final http.Client _http;

  Uri _uri(String path, [Map<String, String>? query]) {
    final root = baseUrl.endsWith('/')
        ? baseUrl.substring(0, baseUrl.length - 1)
        : baseUrl;
    return Uri.parse('$root$path').replace(queryParameters: query);
  }

  Map<String, String> _headers([Map<String, String>? extra]) {
    final headers = <String, String>{
      'Accept': 'application/json',
      ...?extra,
    };
    final trimmed = token.trim();
    if (trimmed.isNotEmpty) {
      headers['X-FieldLog-Local-Token'] = trimmed;
      headers['Authorization'] = 'Bearer $trimmed';
    }
    return headers;
  }

  Future<http.Response> _send(Future<http.Response> Function() call) async {
    final response = await call();
    if (response.statusCode >= 400) {
      throw FieldLogApiException(
        response.statusCode,
        response.body.isEmpty ? 'HTTP ${response.statusCode}' : response.body,
      );
    }
    return response;
  }

  Future<NodeInfo> getNodeInfo() async {
    final response = await _send(
      () => _http.get(_uri('/api/node/info'), headers: _headers()),
    );
    return NodeInfo.fromJson(jsonDecode(response.body) as Map<String, dynamic>);
  }

  Future<List<EntryManifest>> listEntries() async {
    final response = await _send(
      () => _http.get(_uri('/api/entries'), headers: _headers()),
    );
    final decoded = jsonDecode(response.body);
    if (decoded is! List) return const [];
    return decoded
        .map((item) => EntryManifest.fromJson(Map<String, dynamic>.from(item as Map)))
        .toList();
  }

  Future<EntryManifest> getEntry(String entryId) async {
    final response = await _send(
      () => _http.get(_uri('/api/entries/$entryId'), headers: _headers()),
    );
    return EntryManifest.fromJson(
      jsonDecode(response.body) as Map<String, dynamic>,
    );
  }

  Future<EntryManifest> createEntry({
    required String mimeType,
    String? audioMode,
    List<String> audioSources = const [],
  }) async {
    final response = await _send(
      () => _http.post(
        _uri('/api/entries'),
        headers: _headers({'Content-Type': 'application/json'}),
        body: jsonEncode({
          'mime_type': mimeType,
          'audio_mode': ?audioMode,
          'audio_sources': audioSources,
        }),
      ),
    );
    return EntryManifest.fromJson(
      jsonDecode(response.body) as Map<String, dynamic>,
    );
  }

  Future<void> uploadChunk({
    required String entryId,
    required List<int> bytes,
    required int durationMs,
  }) async {
    await _send(
      () => _http.post(
        _uri('/api/entries/$entryId/chunks'),
        headers: _headers({
          'Content-Type': 'application/octet-stream',
          'x-duration-ms': '$durationMs',
        }),
        body: bytes,
      ),
    );
  }

  Future<EntryManifest> uploadPoster({
    required String entryId,
    required List<int> bytes,
  }) async {
    final response = await _send(
      () => _http.post(
        _uri('/api/entries/$entryId/poster'),
        headers: _headers({'Content-Type': 'application/octet-stream'}),
        body: bytes,
      ),
    );
    return EntryManifest.fromJson(
      jsonDecode(response.body) as Map<String, dynamic>,
    );
  }

  Future<EntryManifest> finalizeEntry(String entryId) async {
    final response = await _send(
      () => _http.post(
        _uri('/api/entries/$entryId/finalize'),
        headers: _headers(),
      ),
    );
    return EntryManifest.fromJson(
      jsonDecode(response.body) as Map<String, dynamic>,
    );
  }

  Future<List<LogEvent>> syncLog({int since = 0}) async {
    final response = await _send(
      () => _http.get(
        _uri('/api/sync/log', {'since': '$since'}),
        headers: _headers(),
      ),
    );
    final decoded = jsonDecode(response.body);
    if (decoded is! List) return const [];
    return decoded
        .map((item) => LogEvent.fromJson(Map<String, dynamic>.from(item as Map)))
        .toList();
  }

  Future<Uint8List> getBlock(String sha256) async {
    final response = await _send(
      () => _http.get(_uri('/api/blocks/$sha256'), headers: _headers()),
    );
    return response.bodyBytes;
  }

  Future<Uint8List?> voiceTurn(List<int> audioBytes) async {
    final response = await _http.post(
      _uri('/api/voice/turn'),
      headers: _headers({'Content-Type': 'application/octet-stream'}),
      body: audioBytes,
    );
    if (response.statusCode == 204) return null;
    if (response.statusCode >= 400) {
      throw FieldLogApiException(response.statusCode, response.body);
    }
    return response.bodyBytes;
  }

  Future<void> voiceReset() async {
    final response = await _http.post(
      _uri('/api/voice/reset'),
      headers: _headers(),
    );
    if (response.statusCode >= 400) {
      throw FieldLogApiException(response.statusCode, response.body);
    }
  }

  void close() => _http.close();
}
