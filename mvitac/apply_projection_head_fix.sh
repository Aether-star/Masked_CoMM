#!/bin/bash
# MVitAC方案1修复脚本：添加projection head支持

echo "🔧 开始修改MVitAC代码以支持projection head..."

# ============================================================================
# 1. 修改 mvitac.py - 保存projection head权重
# ============================================================================
echo "📝 步骤1: 修改 mvitac.py 保存projection head..."

# 在保存最佳模型时添加projection head
sed -i "/save_checkpoint({/,/'optimizer': optimizer.state_dict(),/s/'state_dict_tac': model.tactile_base_q.state_dict(),/'state_dict_tac': model.tactile_base_q.state_dict(),\n                'state_dict_vis_head_intra': model.vision_head_intra_q.state_dict(),\n                'state_dict_tac_head_intra': model.tactile_head_intra_q.state_dict(),\n                'state_dict_vis_head_inter': model.vision_head_inter_q.state_dict(),\n                'state_dict_tac_head_inter': model.tactile_head_inter_q.state_dict(),/" mvitac.py

# 在保存Top-5模型时添加projection head
sed -i "/save_checkpoint({/,/'loss': current_loss,/s/'state_dict_tac': model.tactile_base_q.state_dict(),/'state_dict_tac': model.tactile_base_q.state_dict(),\n                'state_dict_vis_head_intra': model.vision_head_intra_q.state_dict(),\n                'state_dict_tac_head_intra': model.tactile_head_intra_q.state_dict(),\n                'state_dict_vis_head_inter': model.vision_head_inter_q.state_dict(),\n                'state_dict_tac_head_inter': model.tactile_head_inter_q.state_dict(),/" mvitac.py

# 在保存最终checkpoint时添加projection head
sed -i "/checkpoint_name = 'checkpoint/,/}, filename=os.path.join/s/'state_dict_tac': model.tactile_base_q.state_dict(),/'state_dict_tac': model.tactile_base_q.state_dict(),\n    'state_dict_vis_head_intra': model.vision_head_intra_q.state_dict(),\n    'state_dict_tac_head_intra': model.tactile_head_intra_q.state_dict(),\n    'state_dict_vis_head_inter': model.vision_head_inter_q.state_dict(),\n    'state_dict_tac_head_inter': model.tactile_head_inter_q.state_dict(),/" mvitac.py

echo "✅ mvitac.py 修改完成"

# ============================================================================
# 2. 修改 evaluate.py - 添加projection head
# ============================================================================
echo "📝 步骤2: 修改 evaluate.py 添加projection head..."

# 2.1 在FeatureExtractor的__init__中添加projection head创建
sed -i '/self.tactile_encoder = self._create_resnet(6)/a\        \n        # 🔥 添加投影头（与训练时一致）\n        self.rgb_projection = self._create_projection_head()\n        self.tactile_projection = self._create_projection_head()' evaluate.py

# 2.2 在加载权重后添加projection head权重加载
sed -i '/self.tactile_encoder.load_state_dict(adapt_dict(checkpoint\[.state_dict_tac.\]), strict=False)/a\        \n        # 🔥 加载projection head权重（如果存在）\n        if '"'"'state_dict_vis_head_intra'"'"' in checkpoint:\n            self.rgb_projection.load_state_dict(adapt_dict(checkpoint['"'"'state_dict_vis_head_intra'"'"']), strict=False)\n            self.tactile_projection.load_state_dict(adapt_dict(checkpoint['"'"'state_dict_tac_head_intra'"'"']), strict=False)\n            print("✅ 成功加载projection head权重")\n        else:\n            print("⚠️  Checkpoint中没有projection head权重，使用随机初始化")' evaluate.py

# 2.3 添加_create_projection_head方法
sed -i '/def _create_resnet(self, n_channels):/i\    def _create_projection_head(self):\n        """创建投影头（与训练时的head_intra一致）"""\n        if self.nn_model == '"'"'resnet18'"'"':\n            return nn.Sequential(\n                nn.Linear(512, 2048),\n                nn.ReLU(),\n                nn.Dropout(0.5),\n                nn.Linear(2048, 128)\n            )\n        elif self.nn_model == '"'"'resnet50'"'"':\n            return nn.Sequential(\n                nn.Linear(2048, 2048),\n                nn.ReLU(),\n                nn.Dropout(0.5),\n                nn.Linear(2048, 128)\n            )\n    \n' evaluate.py

# 2.4 修改forward方法使用projection head
sed -i '/def forward(self, rgb, tac):/,/return torch.cat/c\    @torch.no_grad()\n    def forward(self, rgb, tac):\n        """前向传播，使用projection head提取特征"""\n        # 提取base特征\n        f_v_base = self.rgb_encoder(rgb)      # [B, 512]\n        f_t_base = self.tactile_encoder(tac)  # [B, 512]\n        \n        # 🔥 通过投影头（使用intra head，因为它学习模态内判别性特征）\n        f_v = self.rgb_projection(f_v_base)   # [B, 128]\n        f_t = self.tactile_projection(f_t_base)  # [B, 128]\n        \n        return torch.cat((f_v, f_t), dim=1)  # [B, 256]' evaluate.py

# 2.5 修改分类器输入维度从1024改为256
sed -i 's/classifier = SimpleLinearHead(in_dim=1024, num_classes=num_train_classes)/classifier = SimpleLinearHead(in_dim=256, num_classes=num_train_classes)/' evaluate.py

echo "✅ evaluate.py 修改完成"

# ============================================================================
# 3. 验证修改
# ============================================================================
echo ""
echo "🔍 验证修改结果..."
echo ""
echo "=== mvitac.py 中的projection head保存 ==="
grep -A 5 "state_dict_vis_head_intra" mvitac.py | head -20
echo ""
echo "=== evaluate.py 中的projection head定义 ==="
grep -A 10 "_create_projection_head" evaluate.py | head -15
echo ""
echo "=== evaluate.py 中的forward方法 ==="
grep -A 10 "def forward(self, rgb, tac):" evaluate.py | head -15
echo ""

echo "✅ 所有修改完成！"
echo ""
echo "📋 修改摘要："
echo "  1. mvitac.py: 保存时包含4个projection head的权重"
echo "  2. evaluate.py: 添加projection head并使用128维特征"
echo "  3. evaluate.py: 分类器输入维度从1024改为256"
echo ""
echo "⚠️  注意：现有的checkpoint没有projection head权重，需要："
echo "  选项A: 重新训练模型（推荐）"
echo "  选项B: 使用随机初始化的projection head + fine-tune"
echo ""
