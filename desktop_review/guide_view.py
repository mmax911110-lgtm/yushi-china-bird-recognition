"""Offline field guide: thumbnail browser, species portrait and adjacent sound evidence."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import ttk

PAPER='#f3f5ed'
CARD='#ffffff'
INK='#203a31'
MUTED='#627267'
GREEN='#24684f'


def read_image(path,size):
    from PIL import Image,ImageOps
    with Image.open(path) as opened:
        return ImageOps.contain(ImageOps.exif_transpose(opened).convert('RGB'),size,Image.Resampling.LANCZOS)


class GuideView:
    def __init__(self,library,parent):
        self.library=library;self.catalog=library.catalog;self.parent=parent
        self.P=library.app._px;self.family=library.app.family
        self.pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='guide-photos')
        self.thumbs=OrderedDict();self.thumb_jobs={};self.portrait_job=None
        self.portrait=None;self.portrait_tk=None;self.selected=None;self.query_after=None;self.thumb_after=None
        self.query=tk.StringVar();self.only_photos=tk.BooleanVar();self.only_audio=tk.BooleanVar()
        self.count_text=tk.StringVar();self.title=tk.StringVar(value='中国鸟类图鉴');self.subtitle=tk.StringVar()
        self.photo_credit=tk.StringVar();self.sound_title=tk.StringVar(value='叫声参考')
        self.configure_style();self.build()
        self.query.trace_add('write',lambda *_:self.schedule_search())

    def configure_style(self):
        p=self.P;style=ttk.Style(self.parent);self.style='Guide'+str(id(self))
        style.configure(self.style+'.Treeview',background=CARD,fieldbackground=CARD,foreground=INK,
                        rowheight=p(64),font=(self.family,10),borderwidth=0)
        style.configure(self.style+'.Treeview.Heading',font=(self.family,10,'bold'),padding=(p(8),p(8)),background='#e5ecdf',foreground=INK)
        style.map(self.style+'.Treeview',background=[('selected','#d6e9da')],foreground=[('selected','#153d2c')])
        style.configure('Guide.Card.TFrame',background=CARD)
        style.configure('Guide.Paper.TFrame',background=PAPER)
        style.configure('Guide.Title.TLabel',background=CARD,foreground=INK,font=(self.family,20,'bold'))
        style.configure('Guide.Subtitle.TLabel',background=CARD,foreground=MUTED,font=(self.family,11))
        style.configure('Guide.Credit.TLabel',background=CARD,foreground=MUTED,font=(self.family,9))
        style.configure('Guide.Play.TButton',font=(self.family,11,'bold'),padding=(p(16),p(7)),background=GREEN,foreground='white')
        style.map('Guide.Play.TButton',background=[('active','#32845f'),('disabled','#dde5d9')],foreground=[('disabled','#788579')])

    def build(self):
        p=self.P;parent=self.parent
        parent.columnconfigure(0,weight=1);parent.rowconfigure(2,weight=1)
        search=ttk.Frame(parent);search.grid(row=0,column=0,sticky='ew',pady=(0,p(8)))
        search.columnconfigure(1,weight=1)
        ttk.Label(search,text='查找鸟种',font=(self.family,11,'bold')).grid(row=0,column=0,padx=(0,p(12)))
        self.search_entry=ttk.Entry(search,textvariable=self.query,font=(self.family,11))
        self.search_entry.grid(row=0,column=1,sticky='ew',ipady=p(5))
        self.search_entry.bind('<Escape>',lambda e:self.query.set(''))
        ttk.Button(search,text='清空',command=lambda:self.query.set('')).grid(row=0,column=2,padx=p(6))
        ttk.Checkbutton(search,text='有图片',variable=self.only_photos,command=self.refresh).grid(row=0,column=3,padx=p(5))
        ttk.Checkbutton(search,text='有叫声',variable=self.only_audio,command=self.refresh).grid(row=0,column=4,padx=p(5))
        ttk.Label(parent,textvariable=self.count_text,foreground=MUTED).grid(row=1,column=0,sticky='w',pady=(0,p(10)))
        self.body=ttk.Panedwindow(parent,orient='horizontal');self.body.grid(row=2,column=0,sticky='nsew')
        left=ttk.Frame(self.body,style='Guide.Card.TFrame');right=ttk.Frame(self.body,style='Guide.Card.TFrame',padding=p(14))
        self.body.add(left,weight=3);self.body.add(right,weight=7)
        self.tree=ttk.Treeview(left,columns=('media',),show='tree headings',style=self.style+'.Treeview',selectmode='browse')
        self.tree.heading('#0',text='鸟种 · 点击查看，双击听叫声')
        self.tree.heading('media',text='素材')
        self.tree.column('#0',width=p(290),minwidth=p(215),stretch=True)
        self.tree.column('media',width=p(68),minwidth=p(60),anchor='center',stretch=False)
        self.scroll=ttk.Scrollbar(left,command=self.scroll_tree);self.scroll.pack(side='right',fill='y')
        self.tree.configure(yscrollcommand=self.scroll_changed)
        self.tree.pack(fill='both',expand=True)
        self.tree.bind('<<TreeviewSelect>>',self.select_species)
        self.tree.bind('<Double-Button-1>',lambda e:self.parent.after_idle(lambda:self.reference_audio(play=True)))
        self.tree.bind('<Configure>',lambda e:self.schedule_thumbs())
        right.columnconfigure(0,weight=1);right.rowconfigure(1,weight=3,minsize=p(130));right.rowconfigure(3,weight=1,minsize=p(100))
        title=ttk.Frame(right,style='Guide.Card.TFrame');title.grid(row=0,column=0,sticky='ew',pady=(0,p(6)))
        self.name_label=ttk.Label(title,textvariable=self.title,style='Guide.Title.TLabel',wraplength=p(650))
        self.name_label.pack(anchor='w')
        self.sub_label=ttk.Label(title,textvariable=self.subtitle,style='Guide.Subtitle.TLabel',wraplength=p(650))
        self.sub_label.pack(anchor='w',pady=(p(2),p(4)))
        portrait=ttk.Frame(right,style='Guide.Card.TFrame');portrait.grid(row=1,column=0,sticky='nsew')
        portrait.columnconfigure(0,weight=1);portrait.rowconfigure(0,weight=1)
        self.canvas=tk.Canvas(portrait,bg='#eaf0e4',height=p(250),highlightthickness=0,cursor='hand2')
        self.canvas.grid(row=0,column=0,sticky='nsew')
        self.canvas.bind('<Configure>',self.draw_portrait);self.canvas.bind('<Double-Button-1>',self.zoom)
        self.credit_label=ttk.Label(portrait,textvariable=self.photo_credit,style='Guide.Credit.TLabel',wraplength=p(650))
        self.credit_label.grid(row=1,column=0,sticky='ew',pady=(p(5),p(7)))
        right.bind('<Configure>',self.wrap_details)
        sound=ttk.LabelFrame(right,text=' 叫声与声谱图 ',padding=p(8));sound.grid(row=2,column=0,sticky='ew',pady=(0,p(8)))
        # The library's one playback panel moves between this host and the audio evidence page.
        self.audio_host=ttk.Frame(sound,height=p(205));self.audio_host.pack(fill='x');self.audio_host.pack_propagate(False)
        details=ttk.Notebook(right);details.grid(row=3,column=0,sticky='nsew')
        info=ttk.Frame(details);credit=ttk.Frame(details);details.add(info,text='观察要点');details.add(credit,text='图片与录音来源')
        self.info_text=library_text(info,self.family)
        source_row=ttk.Frame(credit);source_row.pack(fill='x',padx=p(8),pady=p(5))
        self.image_source_button=ttk.Button(source_row,text='查看图片来源',command=lambda:self.open_source('image'))
        self.image_source_button.pack(side='left')
        self.audio_source_button=ttk.Button(source_row,text='查看录音来源',command=lambda:self.open_source('audio'))
        self.audio_source_button.pack(side='left',padx=p(8))
        self.credit_text=library_text(credit,self.family)
        self.body.bind('<Configure>',self.layout_once)
        self.sash_set=False

    def layout_once(self,event=None):
        if self.sash_set or self.body.winfo_width()<200:return
        self.sash_set=True;self.body.sashpos(0,round(self.body.winfo_width()*.31))

    def wrap_details(self,event):
        width=max(self.P(240),event.width-self.P(28))
        for widget in (self.name_label,self.sub_label,self.credit_label):widget.configure(wraplength=width)

    def schedule_search(self):
        if self.query_after:self.parent.after_cancel(self.query_after)
        self.query_after=self.parent.after(180,self.refresh)

    def refresh(self):
        if self.query_after:self.parent.after_cancel(self.query_after);self.query_after=None
        rows=[r for r in self.catalog.search(self.query.get()) if (not self.only_photos.get() or r.get('reference_image')) and (not self.only_audio.get() or r.get('audio'))]
        previous=self.selected['species_id'] if self.selected else None
        self.tree.delete(*self.tree.get_children());self.thumbs.clear()
        for r in rows:
            media=('图' if r.get('reference_image') else '—')+' / '+('声' if r.get('audio') else '—')
            self.tree.insert('','end',iid=r['species_id'],text=r['common_name']+'\n'+r['scientific_name'],values=(media,))
        all_rows=self.catalog.rows
        self.count_text.set(f"共 {len(all_rows):,} 种中国鸟类 · {sum(bool(r.get('reference_image')) for r in all_rows):,} 种有图片 · {sum(bool(r.get('audio')) for r in all_rows):,} 种可听叫声    |    当前 {len(rows):,} 种")
        if rows:
            key=previous if previous in {r['species_id'] for r in rows} else rows[0]['species_id']
            self.tree.selection_set(key);self.tree.see(key)
        else:
            self.library.reset_preview();self.selected=None;self.title.set('没有找到对应鸟种');self.subtitle.set('试试中文名、完整学名、英文名或清空筛选。')
            self.photo_credit.set('');self.image_source_button.configure(state='disabled');self.audio_source_button.configure(state='disabled')
            self.library.preview_status.set('没有匹配的鸟种，请调整搜索条件。')
            self.portrait=None;self.draw_portrait();put_text(self.info_text,'');put_text(self.credit_text,'')
        self.schedule_thumbs()

    def scroll_tree(self,*args):self.tree.yview(*args);self.schedule_thumbs()
    def scroll_changed(self,*args):self.scroll.set(*args);self.schedule_thumbs()
    def schedule_thumbs(self):
        if self.thumb_after:self.parent.after_cancel(self.thumb_after)
        self.thumb_after=self.parent.after(60,self.load_visible_thumbs)

    def load_visible_thumbs(self):
        self.thumb_after=None
        visible={self.tree.identify_row(y) for y in range(0,self.tree.winfo_height(),max(1,self.P(32)))}-{''}
        for key in visible:
            r=self.catalog.by_id.get(key);photo=r.get('reference_image') if r else None
            if not photo or key in self.thumb_jobs:continue
            if key in self.thumbs:
                self.tree.item(key,image=self.thumbs[key]);self.thumbs.move_to_end(key);continue
            try:path=self.catalog.resolve(photo['path'])
            except ValueError:continue
            self.thumb_jobs[key]=self.pool.submit(read_image,path,(self.P(66),self.P(52)))

    def select_species(self,event=None):
        choice=self.tree.selection()
        if not choice:return
        self.library.reset_preview();r=self.catalog.by_id[choice[0]];self.selected=r;self.library.guide_row=r
        self.title.set(r['common_name'])
        self.subtitle.set(r['scientific_name']+'  ·  '+(r.get('english_name') or ''))
        self.portrait=None;self.draw_portrait()
        photo=r.get('reference_image')
        self.image_source_button.configure(state='normal' if photo else 'disabled')
        self.audio_source_button.configure(state='normal' if r.get('audio') else 'disabled')
        if self.portrait_job:self.portrait_job[1].cancel()
        self.portrait_job=None
        if photo:
            author=photo.get('author','')
            if len(author)>85:author=author[:85]+'…'
            self.photo_credit.set(f"图片：{author} · {photo.get('license','')}    双击照片放大")
            self.portrait_job=(r['species_id'],self.pool.submit(read_image,self.catalog.resolve(photo['path']),(1400,1000)))
        else:self.photo_credit.set('尚未找到可核验的同种参考图片。')
        facts=[]
        if r.get('taxonomy_warning'):facts.append(r['taxonomy_warning'])
        for key,title in [('distribution','分布'),('habitat','生境'),('identification','鉴别要点'),('voice','声音特点')]:
            value=r.get(key)
            if value and '尚未收录' not in value:facts.append(title+'\n'+value)
        if not facts:facts.append('参考资料正在补充。可先对照本种图片与野外录音；不同年龄、性别和季节的外观、叫声可能不同。')
        put_text(self.info_text,'\n\n'.join(facts))
        credits=[]
        if photo:credits.append('图片\n'+str(photo.get('author',''))+' · '+str(photo.get('license',''))+'\n'+str(photo.get('source_url') or photo.get('source') or '')+'\n'+str(photo.get('license_url') or ''))
        for a in r.get('audio',[]):
            grade={'research':'社区研究级记录','needs_id':'来源记录仍待社区鉴定'}.get(a.get('quality_grade'),'来源鉴定状态见原始记录')
            credits.append('参考录音\n'+str(a.get('author',''))+' · '+str(a.get('license',''))+'\n'+str(a.get('source_url',''))+'\n'+str(a.get('recording_type','野外录音，可能含背景声与其他鸟声'))+'\n'+grade)
        credits.extend(r.get('source_urls',[]));put_text(self.credit_text,'\n\n'.join(credits) or '来源资料暂缺。')
        if r.get('audio'):self.reference_audio()
        else:self.library.preview_status.set('本种叫声暂缺；不会用近似种的声音代替。')

    def reference_audio(self,play=False):
        if not self.selected or not self.selected.get('audio'):return
        a=self.selected['audio'][0]
        credit=f"{self.selected['common_name']} · {a.get('duration_seconds',0):.1f}秒参考录音 · {a.get('author','')} / {a.get('license','')}"
        self.library.preview(self.catalog.resolve(a['path']),'guide',0,credit)
        self.library.play_when_ready=play
        spectrum=a.get('spectrogram_path')
        if spectrum:
            try:
                from PIL import Image
                with Image.open(self.catalog.resolve(spectrum)) as im:self.library.spectrum_source=im.convert('RGB')
                self.library.render_spectrum()
            except (OSError,ValueError):pass

    def open_source(self,kind):
        if not self.selected:return
        media=self.selected.get('reference_image') if kind=='image' else next(iter(self.selected.get('audio',[])),None)
        if media:
            url=media.get('source_url') or media.get('source') or ''
            if url.startswith(('https://','http://')):
                import webbrowser
                webbrowser.open(url)

    def draw_portrait(self,event=None):
        from PIL import ImageOps,ImageTk
        c=self.canvas;w,h=max(1,c.winfo_width()),max(1,c.winfo_height());c.delete('all')
        if self.portrait is None:
            c.create_text(w//2,h//2,text='正在准备参考图片…' if self.selected and self.selected.get('reference_image') else '本种参考图片待补充',fill=MUTED,font=(self.family,12))
            return
        fitted=ImageOps.contain(self.portrait,(max(1,w-8),max(1,h-8)))
        self.portrait_tk=ImageTk.PhotoImage(fitted,master=self.parent);c.create_image(w//2,h//2,image=self.portrait_tk)

    def zoom(self,event=None):
        if self.portrait is not None:self.library.app._open_zoom_modal(self.portrait.copy(),self.title.get()+' · '+self.selected['scientific_name'])

    def poll(self):
        from PIL import ImageTk
        if self.portrait_job and self.portrait_job[1].done():
            key,future=self.portrait_job;self.portrait_job=None
            if self.selected and self.selected['species_id']==key:
                try:self.portrait=future.result();self.draw_portrait()
                except Exception:self.photo_credit.set('参考图片无法读取，请查看来源资料。')
        for key,future in list(self.thumb_jobs.items()):
            if not future.done():continue
            del self.thumb_jobs[key]
            if not self.tree.exists(key):continue
            try:
                self.thumbs[key]=ImageTk.PhotoImage(future.result(),master=self.parent)
                self.tree.item(key,image=self.thumbs[key])
            except Exception:continue
            while len(self.thumbs)>80:
                old,_=self.thumbs.popitem(last=False)
                if self.tree.exists(old):self.tree.item(old,image='')

    def close(self):
        if self.query_after:self.parent.after_cancel(self.query_after)
        if self.thumb_after:self.parent.after_cancel(self.thumb_after)
        self.pool.shutdown(wait=False,cancel_futures=True)


def library_text(parent,family):
    frame=ttk.Frame(parent);frame.pack(fill='both',expand=True)
    text=tk.Text(frame,wrap='word',font=(family,10),background=CARD,foreground=INK,
                 relief='flat',padx=12,pady=10,height=3,width=1,bd=0)
    scroll=ttk.Scrollbar(frame,command=text.yview);text.configure(yscrollcommand=scroll.set)
    scroll.pack(side='right',fill='y');text.pack(fill='both',expand=True);return text


def put_text(widget,text):
    widget.configure(state='normal');widget.delete('1.0','end');widget.insert('end',text);widget.configure(state='disabled')
