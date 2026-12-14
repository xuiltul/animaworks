> 確認したコミット: d6bad2fc4

# 設計判断を仕事の流れから読む

一つの依頼を受け、前回の記録を探し、別の担当に任せ、結果を返す。この間に何を自動で渡し、何を明示するのかを追う。

## 会話が始まるとき

```mermaid
sequenceDiagram
    participant U as User
    participant R as Anima root
    participant T as Task runner
    participant M as Memory
    U->>R: Chat via server
    R->>T: Start turn
    T->>M: Sender and open work
    M-->>T: Context
    opt Evidence needed
        T->>M: search_memory
        M-->>T: Matches
        T->>M: read_memory_file
    end
    T-->>R: Answer and events
    R-->>U: Stream via server
```

人間のチャットでは送信者のプロフィールと未完了の仕事が手がかりになる。前回の承認がどの版に対するものかは、該当する記録を検索し、原文で確かめる。直近の送信記録は連絡の重複防止に使う。詳細は[実行時の記憶](../memory/priming.md)を参照。

## 記録と判断を分ける理由

```mermaid
flowchart LR
    Logs[Activity] --> Summary[Episode summary]
    Summary --> Next[Next chat]
    Files[Knowledge and procedures] --> Index[Search index]
    Summary --> Index
    Index --> Hits[Matches]
    Hits --> Check[Read original]
    Check --> Review[Review or update]
    Review --> Files
```

会話終了時の要約は次回への引き継ぎにも使う。要約から抜けた条件は、元の記録を読んで取り戻す。索引は再構築できるが、記録そのものを失うと根拠も失われる。日々の要約、索引保守、知識本文の修正を分けて扱う理由である。

## 自律性をどう評価するか

人間の相談を受けた担当が自分でタスクを登録することもある。登録元だけで発案者を数えると、その相談が消える。発端、担当、判定、結果を一件ずつ結び付ける。たとえば「送信できるか」という依頼なら、誰が仕様を決め、どの版を試し、誰が送信を許可したかを別々に記録する。

[運用事例](../case-studies/team.md) · [委任の実習](../guides/handoffs.md)
