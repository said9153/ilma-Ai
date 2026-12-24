import 'package:ilma_ai/api.dart';
import 'package:ilma_ai/store.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('চ্যাট JSON-এ সেভ করে আবার পড়া যায়', () {
    final chat = Chat(
      id: '1',
      title: 'পরীক্ষা',
      messages: [
        ChatMessage(role: 'user', content: 'হ্যালো'),
        ChatMessage(role: 'assistant', content: '⚠️ সমস্যা', error: true),
      ],
    );
    final back = Chat.fromJson(chat.toJson());
    expect(back.title, 'পরীক্ষা');
    expect(back.messages.length, 2);
    expect(back.messages.last.error, isTrue);
  });
}
