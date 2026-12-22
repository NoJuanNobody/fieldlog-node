import 'dart:convert';

import 'package:http/http.dart' as http;

class LlmClient {
  LlmClient({
    required this.baseUrl,
    required this.apiKey,
    required this.model,
    http.Client? httpClient,
  }) : _http = httpClient ?? http.Client();

  final String baseUrl;
  final String apiKey;
  final String model;
  final http.Client _http;

  Future<String> complete({
    required String userText,
    List<Map<String, String>> history = const [],
  }) async {
    final root = baseUrl.endsWith('/')
        ? baseUrl.substring(0, baseUrl.length - 1)
        : baseUrl;
    final uri = Uri.parse('$root/chat/completions');
    final messages = <Map<String, String>>[
      {
        'role': 'system',
        'content':
            'You are FieldLog, a concise field companion. Answer in short spoken sentences. Do not use markdown.',
      },
      ...history,
      {'role': 'user', 'content': userText},
    ];
    final response = await _http.post(
      uri,
      headers: {
        'Content-Type': 'application/json',
        'Authorization': 'Bearer $apiKey',
        'HTTP-Referer': 'https://fieldlog.local',
        'X-Title': 'FieldLog Mobile',
      },
      body: jsonEncode({
        'model': model,
        'messages': messages,
        'temperature': 0.4,
      }),
    );
    if (response.statusCode >= 400) {
      throw StateError('LLM HTTP ${response.statusCode}: ${response.body}');
    }
    final decoded = jsonDecode(response.body) as Map<String, dynamic>;
    final choices = decoded['choices'] as List?;
    if (choices == null || choices.isEmpty) {
      throw StateError('LLM returned no choices');
    }
    final message = Map<String, dynamic>.from(choices.first['message'] as Map);
    return (message['content'] as String? ?? '').trim();
  }

  void close() => _http.close();
}
