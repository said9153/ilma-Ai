// Ilma AI সার্ভারের সাথে কথা বলা।
// সার্ভার উত্তর দেয় NDJSON আকারে — প্রতি লাইনে একটা JSON:
//   {"delta": "উত্তরের টুকরো"}   {"done": true}   {"error": "কী সমস্যা"}
//   {"status": {...}}  {"sources": [...]}  {"thinking": "..."}  (🌐 Web আর 🧠 Think)

import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

/// 🌐 Web-এর একটা উৎস: উত্তরের [n] চিহ্ন এই নম্বর দেখায়।
class SourceRef {
  SourceRef(this.n, this.title, this.url);

  final int n;
  final String title;
  final String url;

  String get host => Uri.tryParse(url)?.host ?? '';

  Map<String, dynamic> toJson() => {'n': n, 'title': title, 'url': url};

  factory SourceRef.fromJson(Map<String, dynamic> j) => SourceRef(
    (j['n'] as num?)?.toInt() ?? 0,
    j['title'] as String? ?? '',
    j['url'] as String? ?? '',
  );
}

class ChatMessage {
  ChatMessage({
    required this.role,
    required this.content,
    this.error = false,
    this.model,
    this.thinking,
    List<SourceRef>? sources,
    int? ts,
  }) : sources = sources ?? [],
       ts = ts ?? DateTime.now().millisecondsSinceEpoch;

  final String role; // "user" অথবা "assistant"
  String content;
  bool error;
  String? model; // কোন Ilma AI মডেল উত্তর দিয়েছে
  String? thinking; // 🧠 Think: মডেলের ভাবনা
  List<SourceRef> sources; // 🌐 Web: উত্তরের উৎস
  String? status; // উত্তর আসার আগের অগ্রগতি (সেভ হয় না)
  final int ts; // কখন লেখা হয়েছে (milliseconds)

  Map<String, dynamic> toJson() => {
    'role': role,
    'content': content,
    'error': error,
    'model': model,
    'ts': ts,
    if (thinking != null) 'thinking': thinking,
    if (sources.isNotEmpty) 'sources': sources.map((s) => s.toJson()).toList(),
  };

  factory ChatMessage.fromJson(Map<String, dynamic> j) => ChatMessage(
    role: j['role'] as String,
    content: j['content'] as String,
    error: j['error'] as bool? ?? false,
    model: j['model'] as String?,
    thinking: j['thinking'] as String?,
    sources: (j['sources'] as List? ?? [])
        .map((s) => SourceRef.fromJson(s as Map<String, dynamic>))
        .toList(),
    ts: (j['ts'] as num?)?.toInt() ?? 0,
  );
}

/// /api/chat stream-এর একটা লাইন।
sealed class ChatEvent {}

class ModelEvent extends ChatEvent {
  ModelEvent(this.name);
  final String name;
}

class DeltaEvent extends ChatEvent {
  DeltaEvent(this.text);
  final String text;
}

class ThinkingEvent extends ChatEvent {
  ThinkingEvent(this.text);
  final String text;
}

class StatusEvent extends ChatEvent {
  StatusEvent(this.kind, this.text);
  final String kind; // search / read / note
  final String text;
}

class SourcesEvent extends ChatEvent {
  SourcesEvent(this.sources);
  final List<SourceRef> sources;
}

/// এক লাইনের JSON থেকে event; done বা অচেনা লাইন হলে null, error হলে exception।
ChatEvent? parseEvent(Map<String, dynamic> ev) {
  if (ev['error'] != null) throw IlmaException(ev['error'].toString());
  if (ev['model'] != null) return ModelEvent(ev['model'] as String);
  if (ev['delta'] != null) return DeltaEvent(ev['delta'] as String);
  if (ev['thinking'] != null) return ThinkingEvent(ev['thinking'] as String);
  if (ev['status'] is Map) {
    final s = ev['status'] as Map;
    return StatusEvent('${s['kind'] ?? ''}', '${s['text'] ?? ''}');
  }
  if (ev['sources'] is List) {
    return SourcesEvent(
      (ev['sources'] as List)
          .map((s) => SourceRef.fromJson(s as Map<String, dynamic>))
          .toList(),
    );
  }
  return null;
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
  ModelList(
    this.defaultId,
    this.models, {
    this.plansEnabled = false,
    this.webEnabled = false,
  });

  final String defaultId;
  final List<ModelInfo> models;
  final bool plansEnabled; // false হলে সব ফ্রি, Free/Pro/Max ব্যাজ লুকানো
  final bool webEnabled; // সার্ভারে web search (SearXNG) আছে কি না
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
        webEnabled: j['web_enabled'] as bool? ?? false,
      );
    } catch (_) {
      return null;
    }
  }

  /// উত্তর একটু একটু করে (stream) আসে: মডেলের নাম, অগ্রগতি, উৎস, ভাবনা আর উত্তরের টুকরো।
  Stream<ChatEvent> chat(
    List<ChatMessage> history, {
    String? model,
    String mode = 'chat', // chat অথবা code
    bool web = false, // 🌐 উত্তরের আগে web-এ খোঁজা
    bool think = false, // 🧠 ধাপে ধাপে ভাবনা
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
          'web': web,
          'think': think,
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
        if (ev['done'] == true) break;
        final event = parseEvent(ev);
        if (event != null) yield event;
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
