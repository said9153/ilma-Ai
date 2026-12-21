// Ilma AI সার্ভারের সাথে কথা বলা।
// সার্ভার উত্তর দেয় NDJSON আকারে — প্রতি লাইনে একটা JSON:
//   {"delta": "উত্তরের টুকরো"}   {"done": true}   {"error": "কী সমস্যা"}

import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

class ChatMessage {
  ChatMessage({
    required this.role,
    required this.content,
    this.error = false,
    this.model,
    int? ts,
  }) : ts = ts ?? DateTime.now().millisecondsSinceEpoch;

  final String role; // "user" অথবা "assistant"
  String content;
  bool error;
  String? model; // কোন Ilma AI মডেল উত্তর দিয়েছে
  final int ts; // কখন লেখা হয়েছে (milliseconds)

  Map<String, dynamic> toJson() => {
    'role': role,
    'content': content,
    'error': error,
    'model': model,
    'ts': ts,
  };

  factory ChatMessage.fromJson(Map<String, dynamic> j) => ChatMessage(
    role: j['role'] as String,
    content: j['content'] as String,
    error: j['error'] as bool? ?? false,
    model: j['model'] as String?,
    ts: (j['ts'] as num?)?.toInt() ?? 0,
  );
}

/// Ilma AI মডেল পরিবারের একজন সদস্য (Spark / Flow / Summit)।
class ModelInfo {
  ModelInfo({
    required this.id,
    required this.name,
    required this.tagline,
    required this.tier,
    required this.status,
    required this.detail,
  });

  final String id;
  final String name;
  final String tagline;
  final String tier; // free / pro / max
  final String status; // ready / downloading / off / error
  final String detail;

  String get shortName => name.replaceFirst('Ilma AI ', '');

  factory ModelInfo.fromJson(Map<String, dynamic> j) => ModelInfo(
    id: j['id'] as String,
    name: j['name'] as String,
    tagline: j['tagline'] as String? ?? '',
    tier: j['tier'] as String? ?? 'free',
    status: j['status'] as String? ?? 'error',
    detail: j['detail'] as String? ?? '',
  );
}

class ModelList {
  ModelList(this.defaultId, this.models, {this.plansEnabled = false});

  final String defaultId;
  final List<ModelInfo> models;
  final bool plansEnabled; // false হলে সব ফ্রি, Free/Pro/Max ব্যাজ লুকানো
}

class HealthStatus {
  HealthStatus(this.status, this.detail, this.model);

  final String status; // ok / loading / error
  final String detail;
  final String model;
}

class IlmaApi {
  IlmaApi(this.baseUrl);

  final String baseUrl;
  http.Client? _client;

  Uri _uri(String path) =>
      Uri.parse('${baseUrl.replaceAll(RegExp(r'/+$'), '')}$path');

  Future<HealthStatus> health() async {
    try {
      final r = await http
          .get(_uri('/api/health'))
          .timeout(const Duration(seconds: 8));
      final j = jsonDecode(utf8.decode(r.bodyBytes)) as Map<String, dynamic>;
      return HealthStatus(
        j['status'] as String,
        j['detail'] as String? ?? '',
        j['model'] as String? ?? '',
      );
    } catch (_) {
      return HealthStatus('error', 'সার্ভারে সংযোগ নেই', '');
    }
  }

  Future<ModelList?> models() async {
    try {
      final r = await http
          .get(_uri('/api/models'))
          .timeout(const Duration(seconds: 8));
      final j = jsonDecode(utf8.decode(r.bodyBytes)) as Map<String, dynamic>;
      return ModelList(
        j['default'] as String,
        (j['models'] as List)
            .map((m) => ModelInfo.fromJson(m as Map<String, dynamic>))
            .toList(),
        plansEnabled: j['plans_enabled'] as bool? ?? false,
      );
    } catch (_) {
      return null;
    }
  }

  /// উত্তর একটু একটু করে (stream) আসে। কোন মডেল উত্তর দিচ্ছে সেটা [onModel]-এ জানানো হয়।
  Stream<String> chat(
    List<ChatMessage> history, {
    String? model,
    String mode = 'chat', // chat অথবা code
    void Function(String name)? onModel,
  }) async* {
    _client = http.Client();
    try {
      final req = http.Request('POST', _uri('/api/chat'))
        ..headers['Content-Type'] = 'application/json'
        ..body = jsonEncode({
          'messages': history
              .where((m) => !m.error)
              .map((m) => {'role': m.role, 'content': m.content})
              .toList(),
          'model': ?model,
          'mode': mode,
        });

      final res = await _client!.send(req);
      if (res.statusCode != 200) {
        final body = await res.stream.bytesToString();
        String detail;
        try {
          detail = (jsonDecode(body) as Map<String, dynamic>)['detail']
              .toString();
        } catch (_) {
          detail = 'সার্ভার সমস্যা (${res.statusCode})';
        }
        throw IlmaException(detail);
      }

      final lines = res.stream
          .transform(utf8.decoder)
          .transform(const LineSplitter());
      await for (final line in lines) {
        if (line.trim().isEmpty) continue;
        final ev = jsonDecode(line) as Map<String, dynamic>;
        if (ev['error'] != null) throw IlmaException(ev['error'].toString());
        if (ev['model'] != null) onModel?.call(ev['model'] as String);
        if (ev['delta'] != null) yield ev['delta'] as String;
        if (ev['done'] == true) break;
      }
    } on IlmaException {
      rethrow;
    } on http.ClientException catch (e) {
      // stop() চাপলে connection বন্ধ হয় — সেটা error না
      if (_client == null) return;
      throw IlmaException('সার্ভারে সংযোগ হচ্ছে না: ${e.message}');
    } finally {
      _client?.close();
      _client = null;
    }
  }

  /// চলমান উত্তর থামানো।
  void stop() {
    final c = _client;
    _client = null;
    c?.close();
  }
}

class IlmaException implements Exception {
  IlmaException(this.message);

  final String message;

  @override
  String toString() => message;
}
