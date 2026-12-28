"""Generate equal-length English prompts for future profiling and batch tests."""
places='London Paris Boston Dublin Oxford Berlin Rome Prague Vienna Madrid Lisbon Oslo Denver Seattle Chicago Miami Toronto Sydney Melbourne Venice Athens York Bristol Cambridge Glasgow Leeds Liverpool Bath Manchester Edinburgh Brighton Cardiff'.split()
def build(tok):
    data=[]
    for city in places:
        for extra in ('',' simple',' clear',' plain',' everyday'):
            for length in range(1,21):
                detail=' '.join('red green blue gold black white bright old new young tiny quiet tall short rare round silver soft cold warm'.split()[:length])
                text=(f'Write a short story in{extra} English about a traveler in {city} who finds a lost notebook. '
                      f'The first page contains these words: {detail}. '
                      'Explain how the traveler finds the owner. End with a surprise.')
                ids=tok.apply_chat_template([dict(role='user',content=text)],tokenize=True,enable_thinking=False,add_generation_prompt=True)
                ids=list(ids.input_ids if hasattr(ids,'input_ids') else ids)
                if len(ids)==64:
                    data.append(dict(prompt=text,ids=ids))
                    break
            else:continue
            break
        else:raise ValueError(city)
    assert len({tuple(r['ids']) for r in data})==32
    return data
def english(llm):
    tok=llm.get_tokenizer()
    rows=build(tok)
    for r in rows:
        t=tok.apply_chat_template([dict(role='user',content=r['prompt'])],tokenize=True,enable_thinking=False,add_generation_prompt=True)
        assert list(t.input_ids if hasattr(t,'input_ids') else t)==r['ids'] and len(r['ids'])==64
    return [r['ids'] for r in rows]
