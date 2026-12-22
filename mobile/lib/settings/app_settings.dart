class AppSettings {
  AppSettings({
    this.nodeBaseUrl = '',
    this.nodeToken = '',
    this.autoSync = true,
    this.wifiOnlySync = false,
    this.chunkDurationMs = 5000,
    this.ownerEmail = '',
    this.llmApiKey = '',
    this.llmBaseUrl = 'https://openrouter.ai/api/v1',
    this.llmModel = 'meta-llama/llama-3.1-8b-instruct:free',
    this.voiceStandalonePreferred = true,
  });

  String nodeBaseUrl;
  String nodeToken;
  bool autoSync;
  bool wifiOnlySync;
  int chunkDurationMs;
  String ownerEmail;
  String llmApiKey;
  String llmBaseUrl;
  String llmModel;
  bool voiceStandalonePreferred;

  bool get hasNode => nodeBaseUrl.trim().isNotEmpty;
  bool get hasLlmKey => llmApiKey.trim().isNotEmpty;

  String get normalizedNodeBaseUrl {
    var url = nodeBaseUrl.trim();
    if (url.endsWith('/')) url = url.substring(0, url.length - 1);
    return url;
  }

  AppSettings copy() => AppSettings(
        nodeBaseUrl: nodeBaseUrl,
        nodeToken: nodeToken,
        autoSync: autoSync,
        wifiOnlySync: wifiOnlySync,
        chunkDurationMs: chunkDurationMs,
        ownerEmail: ownerEmail,
        llmApiKey: llmApiKey,
        llmBaseUrl: llmBaseUrl,
        llmModel: llmModel,
        voiceStandalonePreferred: voiceStandalonePreferred,
      );

  Map<String, dynamic> toPublicJson() => {
        'node_base_url': nodeBaseUrl,
        'auto_sync': autoSync,
        'wifi_only_sync': wifiOnlySync,
        'chunk_duration_ms': chunkDurationMs,
        'owner_email': ownerEmail,
        'llm_base_url': llmBaseUrl,
        'llm_model': llmModel,
        'voice_standalone_preferred': voiceStandalonePreferred,
      };

  factory AppSettings.fromPublicJson(
    Map<String, dynamic> json, {
    String nodeToken = '',
    String llmApiKey = '',
  }) {
    return AppSettings(
      nodeBaseUrl: json['node_base_url'] as String? ?? '',
      nodeToken: nodeToken,
      autoSync: json['auto_sync'] as bool? ?? true,
      wifiOnlySync: json['wifi_only_sync'] as bool? ?? false,
      chunkDurationMs: (json['chunk_duration_ms'] as num?)?.toInt() ?? 5000,
      ownerEmail: json['owner_email'] as String? ?? '',
      llmApiKey: llmApiKey,
      llmBaseUrl: json['llm_base_url'] as String? ?? 'https://openrouter.ai/api/v1',
      llmModel: json['llm_model'] as String? ??
          'meta-llama/llama-3.1-8b-instruct:free',
      voiceStandalonePreferred:
          json['voice_standalone_preferred'] as bool? ?? true,
    );
  }
}
